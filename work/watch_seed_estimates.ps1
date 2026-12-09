param(
    [Parameter(Mandatory = $true)]
    [int]$MonitoredPid,

    [Parameter(Mandatory = $true)]
    [string]$Campaign
)

$python = "C:\Windows\py.exe"
$updater = "C:\repositories\Polytopia\work\update_seed_estimates.py"

do {
    & $python -3.12 $updater $Campaign --expected-games 30
    if (-not (Get-Process -Id $MonitoredPid -ErrorAction SilentlyContinue)) {
        break
    }
    Start-Sleep -Seconds 30
} while ($true)
