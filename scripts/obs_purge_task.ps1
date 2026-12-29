# Daily trace purge for the local admin-only Langfuse (10-day retention).
# Registered as the Windows scheduled task "TeamMemoryObsPurge" by scripts/register_obs_purge_task.ps1.
# Keys are read at run time from docker/langfuse/.env (git-ignored) so they never appear in the task
# definition or on a command line. In Azure this becomes a Container Apps scheduled job with Key Vault.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root 'docker\langfuse\.env'
$exe = Join-Path $root '.venv\Scripts\team-memory.exe'
$logDir = Join-Path $env:LOCALAPPDATA 'team-memory\logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir 'obs-purge.log'

function Write-Log([string]$msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -FilePath $log -Append -Encoding utf8
}

if (-not (Test-Path $envFile)) { Write-Log "ERROR missing $envFile"; exit 2 }
$wanted = 'LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY', 'TEAM_MEMORY_TRACE_RETENTION_DAYS'
foreach ($line in Get-Content $envFile) {
    if ($line -match '^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$' -and $wanted -contains $Matches[1]) {
        Set-Item -Path "Env:$($Matches[1])" -Value ($Matches[2].Trim('"', "'"))
    }
}
if (-not $env:LANGFUSE_BASE_URL) { $env:LANGFUSE_BASE_URL = 'http://127.0.0.1:3000' }

$out = & $exe obs-purge 2>&1 | Out-String
$code = $LASTEXITCODE
Write-Log "exit=$code $($out.Trim())"
# Keep the log small: last 500 lines.
$lines = Get-Content $log
if ($lines.Count -gt 500) { $lines | Select-Object -Last 500 | Set-Content $log -Encoding utf8 }
exit $code
