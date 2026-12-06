param([ValidateSet('up','status','restart','stop')][string]$Action = 'up')
$ErrorActionPreference = 'Stop'
$compose = Join-Path $PSScriptRoot '../docker-compose.rag.yml'
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker is unavailable. See the Phase 6.1.1 continuation receipt.'
}
docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE) { throw 'Docker daemon is unavailable.' }
switch ($Action) {
    'up'      { docker compose -f $compose up -d --wait --wait-timeout 150 }
    'status'  { docker compose -f $compose ps }
    'restart' { docker compose -f $compose restart evidence-db vector-db }
    'stop'    { docker compose -f $compose stop evidence-db vector-db }
}
if ($LASTEXITCODE) { throw "Database compose action failed: $Action" }
