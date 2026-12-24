param([Parameter(Mandatory=$true)][string]$Backup,[string]$ReleaseHash,[string]$ProtocolHash,[string]$BackupHash,[string]$StatusHash,[string]$RepositoryRoot)
$ErrorActionPreference='Stop'
if (!$RepositoryRoot) { $RepositoryRoot=Split-Path -Parent $PSScriptRoot }
$root=(Resolve-Path -LiteralPath $RepositoryRoot -ErrorAction Stop).Path
$rel='reports/phase_9_6a'
function Assert-PhaseFile([string]$Path,[string]$Expected) {
    if ($Expected -notmatch '^[0-9a-f]{64}$' -or (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Expected) {throw "Digest mismatch $Path"}
}
function Read-PhaseRecord([string]$Path) {
    Get-Content -Raw -Encoding UTF8 -LiteralPath $Path | ConvertFrom-Json
}
function Resolve-PhaseChild([string]$Base,[string]$Name) {
    $p=[IO.Path]::GetFullPath((Join-Path $Base $Name))
    if (!$p.StartsWith(([IO.Path]::GetFullPath($Base).TrimEnd('\')+'\'),[StringComparison]::OrdinalIgnoreCase)) {throw "Unsupported path $Name"}
    $p
}
$manifest=Join-Path $root "$rel/artifact_fingerprints.json"
Assert-PhaseFile $manifest $ReleaseHash
Assert-PhaseFile (Join-Path $root "$rel/comparison_protocol.json") $ProtocolHash
Assert-PhaseFile (Join-Path $Backup 'backup_manifest.json') $BackupHash
Assert-PhaseFile (Join-Path $Backup 'checkpoint_status.json') $StatusHash
$m=Read-PhaseRecord $manifest
$entries=@($m.PSObject.Properties)
$ok=0
foreach($item in $entries) {
    Assert-PhaseFile (Resolve-PhaseChild $root $item.Name) $item.Value
    $ok++
}
$b=Read-PhaseRecord (Join-Path $Backup 'backup_manifest.json')
$s=Read-PhaseRecord (Join-Path $Backup 'checkpoint_status.json')
$files=@($b.files)
$bk=0
$bytes=[long]0
foreach($item in $files) {
    $p=Resolve-PhaseChild $Backup $item.path
    Assert-PhaseFile $p $item.sha256
    if ((Get-Item -LiteralPath $p).Length -ne $item.bytes) {throw "Size mismatch $p"}
    $bytes+=$item.bytes
    $bk++
}
if (!$ok -or $bk -ne ($ok+1) -or $bk -ne $s.verified -or $bytes -ne $b.total_bytes -or $s.manifest -ne $BackupHash -or $b.release -ne $ReleaseHash -or $b.protocol -ne $ProtocolHash -or $s.success -isnot [bool] -or !$s.success) {throw 'Checkpoint mismatch'}
$r=Read-PhaseRecord (Join-Path $root "$rel/readiness.json")
foreach($key in @('phase_9_6a_execution_complete','phase_9_6a_requirements_satisfied','phase_9_6b_ready','historical_remediation_deferred','release_integrity_verified','targeted_tests_passed','comparison_protocol_frozen','historical_dependencies_authenticated','independent_numerical_validation_passed','comparison_eligibility_verified','algorithm_comparison_completed','deterministic_robust_analysis_completed','ablation_matrix_completed','statistical_analysis_completed','research_outputs_generated')) {
    if ($r.$key -isnot [bool] -or !$r.$key) {throw $key}
}
foreach($key in @('historical_requirements_closed','scientific_validation','industrial_readiness','global_optimality_established','phase_9_6_complete','phase_10_started','new_optimization_campaign_executed','new_physical_scenarios_generated','phase_9_6b_started')) {
    if ($r.$key -isnot [bool] -or $r.$key) {throw $key}
}
"Release $ok/$($entries.Count) | Backup $bk/$($files.Count) | Bytes $bytes | Protocol and readiness verified"