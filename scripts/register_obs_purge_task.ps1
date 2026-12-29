# Registers (or updates) the daily "TeamMemoryObsPurge" scheduled task for the current user.
# Runs at 03:00; if the PC was off or asleep then, it runs at the next chance (StartWhenAvailable).
# Remove with: Unregister-ScheduledTask -TaskName TeamMemoryObsPurge -Confirm:$false
$script = Join-Path $PSScriptRoot 'obs_purge_task.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At 3:00AM
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'TeamMemoryObsPurge' -Action $action -Trigger $trigger -Settings $settings `
    -Description 'Team Memory: delete Langfuse traces older than 10 days (admin-only observability).' -Force |
    Select-Object TaskName, State
