param(
    [Parameter(Mandatory = $true)]
    [string]$Campaign,

    [int]$PollSeconds = 60
)

$ErrorActionPreference = "Stop"
$repository = "C:\repositories\Polytopia"
$manifestPath = Join-Path $Campaign "manifest.json"
$statusPath = Join-Path $Campaign "database-finalization-status.json"
$python = "/home/negationist/.cache/polytopia-fairness/venv-gpu/bin/python"
$campaignWsl = "/mnt/c/repositories/Polytopia/data/selfplay/9ab89f5a/seed-probability-30x-20261204"
$started = [DateTime]::UtcNow

function Write-Status([string]$phase, [string]$detail = "") {
    [ordered]@{
        schema = "polytopia-database-finalization-v1"
        phase = $phase
        detail = $detail
        started_at_utc = $started.ToString("o")
        updated_at_utc = [DateTime]::UtcNow.ToString("o")
        database = "data/datasets/fairness.sqlite3"
        campaign = "data/selfplay/9ab89f5a/seed-probability-30x-20261204"
    } | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
}

try {
    Write-Status "waiting_for_replay_audit"
    while ($true) {
        $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
        if ($manifest.status -eq "completed") {
            break
        }
        if ($manifest.status -in @("failed", "verification_failed")) {
            throw "Campaign ended with status '$($manifest.status)': $($manifest.error)"
        }
        Start-Sleep -Seconds $PollSeconds
    }

    Write-Status "appending_verified_games" "$($manifest.verified_games) campaign games"
    $append = "cd /mnt/c/repositories/Polytopia && JAX_PLATFORMS=cpu $python -m polytopia_fairness.dataset append $campaignWsl"
    & wsl.exe -e bash -lc $append
    if ($LASTEXITCODE -ne 0) {
        throw "Dataset append exited with code $LASTEXITCODE"
    }

    Write-Status "checking_database"
    $check = "cd /mnt/c/repositories/Polytopia && JAX_PLATFORMS=cpu $python -m polytopia_fairness.dataset check"
    & wsl.exe -e bash -lc $check
    if ($LASTEXITCODE -ne 0) {
        throw "Dataset check exited with code $LASTEXITCODE"
    }

    Write-Status "recording_final_stats"
    $stats = "cd /mnt/c/repositories/Polytopia && JAX_PLATFORMS=cpu $python -m polytopia_fairness.dataset stats"
    & wsl.exe -e bash -lc $stats
    if ($LASTEXITCODE -ne 0) {
        throw "Dataset stats exited with code $LASTEXITCODE"
    }

    Write-Status "completed" "Verified campaign appended and database integrity check passed"
}
catch {
    Write-Status "failed" $_.Exception.Message
    throw
}
