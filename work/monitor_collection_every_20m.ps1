param(
    [Parameter(Mandatory = $true)]
    [string]$Campaign,

    [Parameter(Mandatory = $true)]
    [int]$CollectorPid,

    [int]$KeepAwakePid = 0,
    [int]$EstimateWatcherPid = 0,
    [int]$IntervalSeconds = 1200
)

$statusPath = Join-Path $Campaign "health-monitor.jsonl"
$collectorLog = "C:\repositories\Polytopia\work\seed-probability-30x-20261204.stdout.log"

do {
    try {
        $manifest = Get-Content -Raw (Join-Path $Campaign "manifest.json") | ConvertFrom-Json
        $estimates = Get-Content -Raw (Join-Path $Campaign "seed-estimates-summary.json") | ConvertFrom-Json
        $log = Get-Item $collectorLog -ErrorAction SilentlyContinue
        $collectorLive = [bool](Get-Process -Id $CollectorPid -ErrorAction SilentlyContinue)
        $record = [ordered]@{
            checked_at_utc = [DateTime]::UtcNow.ToString("o")
            collector_live = $collectorLive
            keep_awake_live = if ($KeepAwakePid) {
                [bool](Get-Process -Id $KeepAwakePid -ErrorAction SilentlyContinue)
            } else { $null }
            estimate_watcher_live = if ($EstimateWatcherPid) {
                [bool](Get-Process -Id $EstimateWatcherPid -ErrorAction SilentlyContinue)
            } else { $null }
            campaign_status = $manifest.status
            completed_games = $manifest.completed_games
            completed_maps = [int]($manifest.completed_games / 30)
            next_seed = $manifest.next_map_seed
            active_shard = $manifest.active_shard
            estimate_seeds = $estimates.completed_seeds
            estimate_games = $estimates.completed_games
            collector_log_age_seconds = if ($log) {
                [math]::Round(((Get-Date) - $log.LastWriteTime).TotalSeconds, 1)
            } else { $null }
            free_gib = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
        }
        ($record | ConvertTo-Json -Compress) | Add-Content -LiteralPath $statusPath -Encoding utf8
    }
    catch {
        ([ordered]@{
            checked_at_utc = [DateTime]::UtcNow.ToString("o")
            monitor_error = $_.Exception.Message
        } | ConvertTo-Json -Compress) | Add-Content -LiteralPath $statusPath -Encoding utf8
        $collectorLive = [bool](Get-Process -Id $CollectorPid -ErrorAction SilentlyContinue)
    }

    if (-not $collectorLive) {
        break
    }
    Start-Sleep -Seconds $IntervalSeconds
} while ($true)
