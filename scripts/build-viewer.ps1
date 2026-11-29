$ErrorActionPreference = 'Stop'
$viewerPath = Join-Path $PSScriptRoot '../vendor/polytopia-bot/web'
Push-Location -LiteralPath $viewerPath
try {
    & npm.cmd ci --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw 'npm ci failed' }
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Viewer build failed' }
} finally {
    Pop-Location
}
