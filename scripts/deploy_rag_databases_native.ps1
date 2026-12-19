param(
    [ValidateSet('up','status','restart','stop','migrate','verify','restart-verify','backup','rag','rag-smoke','rag-evaluate','rag-applicability','rag-applicability-release','rag-scientific-release','rag-expand','rag-audit641','rag-expand-provision','rag-provision641','rag-build641','rag-review','rag-release66')]
    [string]$Action = 'up',
    [string]$SnapshotDir,
    [string]$BackupDir,
    [string[]]$RagArguments
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$runtime = Join-Path $repo '.rag-database-runtime'
$active = if ($env:RECLAIM_RAG_NATIVE_STATE) { $env:RECLAIM_RAG_NATIVE_STATE } else { 'C:/RECLAIM-AI-Workspace/rag-database-servers' }
$pg = Join-Path $runtime 'pgsql/bin'
$qdrant = Join-Path $runtime 'qdrant/qdrant.exe'
$rag = 'C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe'
$pgData = Join-Path $active 'postgres'
$qdrantPid = Join-Path $active 'qdrant.pid'
$pgPort = if ($env:RECLAIM_RAG_POSTGRES_PORT) { [int]$env:RECLAIM_RAG_POSTGRES_PORT } else { 5432 }
$qPort = if ($env:RECLAIM_RAG_QDRANT_PORT) { [int]$env:RECLAIM_RAG_QDRANT_PORT } else { 6333 }
$grpcPort = if ($env:RECLAIM_RAG_QDRANT_GRPC_PORT) { [int]$env:RECLAIM_RAG_QDRANT_GRPC_PORT } else { 6334 }
$env:RECLAIM_QDRANT_URL = "http://127.0.0.1:$qPort"

function Invoke-Pg([string]$Binary, [string[]]$Arguments) {
    & (Join-Path $pg "$Binary.exe") @Arguments
    if ($LASTEXITCODE) { throw "PostgreSQL $Binary failed with exit code $LASTEXITCODE" }
}

function Get-LocalPassword([string]$Name) {
    $credential = Join-Path $active "$Name.dpapi"
    if (!(Test-Path -LiteralPath $credential)) {
        $bytes = New-Object byte[] 32
        $generator = [Security.Cryptography.RandomNumberGenerator]::Create()
        try { $generator.GetBytes($bytes) } finally { $generator.Dispose() }
        $secure = ConvertTo-SecureString -String ([BitConverter]::ToString($bytes).Replace('-', '')) -AsPlainText -Force
        ConvertFrom-SecureString $secure | Set-Content -Encoding ascii -LiteralPath $credential
    }
    $secret = Get-Content -LiteralPath $credential | ConvertTo-SecureString
    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
    try { [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
}

function Get-ProjectQdrant {
    if (Test-Path -LiteralPath $qdrantPid) {
        $process = Get-Process -Id ([int](Get-Content -LiteralPath $qdrantPid)) -ErrorAction SilentlyContinue
        if ($process -and $process.Path -eq $qdrant) { return $process }
    }
}

function Wait-Qdrant {
    for ($try = 0; $try -lt 30; $try++) {
        if (!(Get-ProjectQdrant)) { throw 'Project Qdrant process exited. See its log in the native state directory.' }
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri "$env:RECLAIM_QDRANT_URL/readyz" -TimeoutSec 2
            if ($response.StatusCode -eq 200) { return }
        } catch { Start-Sleep -Milliseconds 750 }
    }
    throw 'Project Qdrant readiness timeout'
}

function Test-ProjectPostgres {
    if (!(Test-Path -LiteralPath (Join-Path $pgData 'PG_VERSION'))) { return $false }
    & (Join-Path $pg 'pg_ctl.exe') status -D $pgData | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Assert-FreePort([int]$Port) {
    $probe = New-Object Net.Sockets.TcpClient
    try { $probe.Connect('127.0.0.1', $Port) } catch [Net.Sockets.SocketException] { return }
    finally { $probe.Dispose() }
    throw "Port $Port is in use. Set a project-specific port override before starting."
}

function Start-ProjectStores {
    New-Item -ItemType Directory -Path $active -Force | Out-Null
    if (!(Test-ProjectPostgres)) {
        Assert-FreePort $pgPort
        $adminPassword = Get-LocalPassword 'postgres-admin'
        if (!(Test-Path -LiteralPath (Join-Path $pgData 'PG_VERSION'))) {
            $pwFile = Join-Path $active 'initdb-password.tmp'
            try {
                Set-Content -LiteralPath $pwFile -Value $adminPassword -Encoding ascii
                Invoke-Pg 'initdb' @('-D', $pgData, '-U', 'postgres', '--auth=scram-sha-256',
                                     '--encoding=UTF8', '--locale=C', "--pwfile=$pwFile")
            } finally { Remove-Item -LiteralPath $pwFile -ErrorAction SilentlyContinue }
        }
        Invoke-Pg 'pg_ctl' @('start', '-w', '-t', '30', '-D', $pgData, '-l',
                             (Join-Path $active 'postgres.log'), '-o', "-h 127.0.0.1 -p $pgPort")
    }
    $env:PGPASSWORD = Get-LocalPassword 'postgres-admin'
    $env:RECLAIM_RAG_POSTGRES_PASSWORD = Get-LocalPassword 'postgres-app'
    $connection = @('-X', '-h', '127.0.0.1', '-p', "$pgPort", '-U', 'postgres', '-v', 'ON_ERROR_STOP=1')
    try {
        $exists = Invoke-Pg 'psql' ($connection + @('-d', 'postgres', '-Atc', "SELECT 1 FROM pg_database WHERE datname='reclaim_ai'"))
        if ($exists -ne '1') { Invoke-Pg 'psql' ($connection + @('-d', 'postgres', '-c', 'CREATE DATABASE reclaim_ai')) }
        $ready = Invoke-Pg 'psql' ($connection + @('-d', 'reclaim_ai', '-Atc',
            "SELECT has_schema_privilege(oid, 'public', 'CREATE') FROM pg_roles WHERE rolname='reclaim_rag'"))
        if ($ready -ne 't') {
            Invoke-Pg 'psql' ($connection + @('-d', 'reclaim_ai', '--single-transaction',
                                               '-f', (Join-Path $PSScriptRoot 'init_rag_postgres.sql')))
        }
    } finally {
        Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
        Remove-Item Env:RECLAIM_RAG_POSTGRES_PASSWORD -ErrorAction SilentlyContinue
    }
    if (!(Get-ProjectQdrant)) {
        Assert-FreePort $qPort
        Assert-FreePort $grpcPort
        $env:QDRANT__SERVICE__HOST = '127.0.0.1'
        $env:QDRANT__SERVICE__HTTP_PORT = "$qPort"
        $env:QDRANT__SERVICE__GRPC_PORT = "$grpcPort"
        $env:QDRANT__STORAGE__STORAGE_PATH = Join-Path $active 'qdrant-storage'
        $env:QDRANT__STORAGE__SNAPSHOTS_PATH = Join-Path $active 'qdrant-snapshots'
        # A dedicated hidden console allows a targeted Ctrl+C while leaving other processes alone.
        $proc = & $rag (Join-Path $PSScriptRoot 'rag_qdrant_process.py') start $qdrant $active
        if ($LASTEXITCODE) { throw 'Could not launch Qdrant' }
        Set-Content -LiteralPath $qdrantPid -Value $proc -Encoding ascii
    }
    Wait-Qdrant
}

function Stop-ProjectStores {
    $process = Get-ProjectQdrant
    if ($process) {
        & $rag (Join-Path $PSScriptRoot 'rag_qdrant_process.py') stop $process.Id
        if ($LASTEXITCODE -and (Get-ProjectQdrant)) { throw 'Could not stop the project Qdrant process' }
        if (!$process.WaitForExit(30000)) { throw 'Project Qdrant did not exit after Ctrl+C' }
    }
    if (Test-ProjectPostgres) { Invoke-Pg 'pg_ctl' @('stop', '-w', '-t', '30', '-m', 'fast', '-D', $pgData) }
}

if ($Action -eq 'up') { Start-ProjectStores }
elseif ($Action -eq 'restart') { Stop-ProjectStores; Start-ProjectStores }
elseif ($Action -eq 'stop') { Stop-ProjectStores }
elseif ($Action -eq 'status') {
    if (!(Test-ProjectPostgres)) { throw 'Project PostgreSQL is not running' }
    Wait-Qdrant
    Invoke-Pg 'pg_isready' @('-h', '127.0.0.1', '-p', "$pgPort", '-d', 'reclaim_ai')
    Invoke-RestMethod -Uri "$env:RECLAIM_QDRANT_URL/" -TimeoutSec 5
} elseif ($Action -eq 'backup') {
    if (!$BackupDir) { throw 'Provide a new project-local directory with -BackupDir' }
    $destination = New-Item -ItemType Directory -Path $BackupDir
    $env:PGPASSWORD = Get-LocalPassword 'postgres-app'
    try {
        Invoke-Pg 'pg_dump' @('-w', '-h', '127.0.0.1', '-p', "$pgPort", '-U', 'reclaim_rag', '-Fc',
                              '-d', 'reclaim_ai', '-f', (Join-Path $destination.FullName 'reclaim_ai.dump'))
    } finally { Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue }
    $collection = if ($env:RECLAIM_QDRANT_COLLECTION) { $env:RECLAIM_QDRANT_COLLECTION }
                  else { 'reclaim_scientific_evidence_v1' }
    $snapshotUrl = "$env:RECLAIM_QDRANT_URL/collections/$([Uri]::EscapeDataString($collection))/snapshots"
    $snapshotResult = Invoke-RestMethod -Method Post -Uri "${snapshotUrl}?wait=true" -TimeoutSec 30
    $snapshotName = $snapshotResult.result.name
    $snapshotFile = Join-Path $destination.FullName 'scientific_vectors.snapshot'
    $serverSnapshot = Join-Path (Join-Path (Join-Path $active 'qdrant-snapshots') $collection) $snapshotName
    if (Test-Path -LiteralPath $serverSnapshot -PathType Leaf) {
        Copy-Item -LiteralPath $serverSnapshot -Destination $snapshotFile
    } else {
        curl.exe --fail --silent --show-error --max-time 180 --output $snapshotFile "$snapshotUrl/$([Uri]::EscapeDataString($snapshotName))"
        if ($LASTEXITCODE) { throw 'Could not download Qdrant backup' }
    }
    if ($snapshotResult.result.checksum -and (Get-FileHash -LiteralPath $snapshotFile).Hash -ne $snapshotResult.result.checksum) {
        throw 'Qdrant backup checksum differs from the server checksum'
    }
    Invoke-Pg 'pg_restore' @('-l', (Join-Path $destination.FullName 'reclaim_ai.dump')) | Out-Null
    Get-ChildItem -LiteralPath $destination.FullName -File | Get-FileHash
} elseif ($Action -eq 'rag-provision641') {
    if ($pgPort -ne 5432 -or $qPort -ne 6333) { throw 'Unexpected native endpoint' }
    if (!(Test-Path -LiteralPath (Join-Path $active 'postgres-admin.dpapi'))) {
        throw 'Existing native PostgreSQL administrator credential is missing'
    }
    $preflight = Get-Content -Raw -LiteralPath (Join-Path $repo 'reports/phase_6_4_1b/preflight.json') | ConvertFrom-Json
    if (!$preflight.passed -or $preflight.sha256 -ne (Get-FileHash -LiteralPath (Join-Path $repo 'reports/phase_6_4_1/corrected_evidence.jsonl')).Hash) {
        throw 'Missing or stale corrected preflight'
    }
    $previous = $env:PGPASSWORD
    try {
        $env:PGPASSWORD = Get-LocalPassword 'postgres-admin'
        Write-Host 'Validating isolated PostgreSQL namespace 1/1'
        Invoke-Pg 'psql' @('-X','-h','127.0.0.1','-p',$pgPort,'-U','postgres','-d','reclaim_ai','-v','ON_ERROR_STOP=1','-f',(Join-Path $PSScriptRoot 'provision641.sql'))
    } finally { $env:PGPASSWORD = $previous }
} elseif ($Action -eq 'rag-expand-provision') {
    if (!(Test-Path -LiteralPath (Join-Path $active 'postgres-admin.dpapi'))) {
        throw 'Existing native PostgreSQL administrator credential is missing'
    }
    $previous = $env:PGPASSWORD
    try {
        $env:PGPASSWORD = Get-LocalPassword 'postgres-admin'
        Invoke-Pg 'psql' @('-h','127.0.0.1','-p',$pgPort,'-U','postgres','-d','reclaim_ai','-v','ON_ERROR_STOP=1','-c','CREATE SCHEMA IF NOT EXISTS reclaim_scientific_evidence_v2 AUTHORIZATION reclaim_rag')
    } finally {
        $env:PGPASSWORD = $previous
    }
} elseif ($Action -in @('rag', 'rag-smoke', 'rag-evaluate', 'rag-applicability', 'rag-applicability-release', 'rag-scientific-release', 'rag-expand', 'rag-audit641', 'rag-build641', 'rag-review', 'rag-release66')) {
    if (!(Test-Path -LiteralPath (Join-Path $active 'postgres-app.dpapi'))) {
        throw 'Existing native PostgreSQL application credential is missing'
    }
    $previous = $env:RECLAIM_EVIDENCE_POSTGRES_DSN
    $password = Get-LocalPassword 'postgres-app'
    $env:RECLAIM_EVIDENCE_POSTGRES_DSN = "host=127.0.0.1 port=$pgPort dbname=reclaim_ai user=reclaim_rag password=$password"
    try {
        $entry = switch ($Action) {
            'rag' { 'run_agentic_rag.py' }
            'rag-smoke' { 'smoke_agentic_rag.py' }
            'rag-evaluate' { 'evaluate_scientific_rag.py' }
            'rag-applicability' { 'validate_applicability.py' }
            'rag-applicability-release' { 'validate_applicability_release.py' }
            'rag-scientific-release' { 'validate_scientific_release.py' }
            'rag-expand' { 'expand_scientific_knowledge_base.py' }
            'rag-release66' { 'verify_review_release.py' }
            'rag-review' { 'review_phase_6_5.py' }
            'rag-build641' { 'build_phase_6_4_1b.py' }
            'rag-audit641' { 'audit_phase_6_4_1.py' }
        }
        & $rag (Join-Path $PSScriptRoot $entry) @RagArguments
        if ($LASTEXITCODE) { throw "RAG CLI exited with code $LASTEXITCODE" }
    } finally {
        $env:RECLAIM_EVIDENCE_POSTGRES_DSN = $previous
    }
} else {
    $password = Get-LocalPassword 'postgres-app'
    $env:RECLAIM_EVIDENCE_POSTGRES_DSN = "host=127.0.0.1 port=$pgPort dbname=reclaim_ai user=reclaim_rag password=$password"
    $migration = @((Join-Path $PSScriptRoot 'verify_rag_database_deployment.py'), $Action, '--service-manager', 'native')
    if ($SnapshotDir) { $migration += @('--snapshot-dir', $SnapshotDir) }
    try {
        & $rag @migration
        if ($LASTEXITCODE) { throw "Native database verification failed with exit code $LASTEXITCODE" }
    } finally { Remove-Item Env:RECLAIM_EVIDENCE_POSTGRES_DSN -ErrorAction SilentlyContinue }
}
