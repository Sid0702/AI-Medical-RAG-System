# Starts the API and the web interface on this computer. Press Ctrl+C to stop both.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
Set-Location $root

$python = Join-Path $root '.venv\Scripts\python.exe'
$node = @('D:\Tools\nodejs\node.exe', (Get-Command node -ErrorAction SilentlyContinue).Source) |
    Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not (Test-Path $python)) { throw 'No .venv found. Follow "Setup on Windows" in readme.md.' }
if (-not $node) { throw 'Node.js was not found.' }
if (-not (Test-Path 'frontend\.next\standalone\server.js')) {
    throw 'The interface is not built yet. Run "npm run build" in the frontend folder.'
}
foreach ($port in 8000, 3000) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $port is in use. Is the application already running?"
    }
}
# A terminal opened before the variable was set does not know it yet.
if (-not $env:HF_HOME) { $env:HF_HOME = [Environment]::GetEnvironmentVariable('HF_HOME', 'User') }

& $python -m alembic upgrade head
if ($LASTEXITCODE) { throw 'The database could not be upgraded.' }

$api = Start-Process $python '-m medical_rag.api' -NoNewWindow -PassThru
try {
    Write-Host 'Loading the search models...'
    while ($true) {
        if ($api.HasExited) { throw 'The API stopped. The reason is shown above.' }
        try { $null = Invoke-WebRequest 'http://127.0.0.1:8000/api/v1/health' -UseBasicParsing -TimeoutSec 2; break }
        catch { Start-Sleep 1 }
    }
    Write-Host ''
    Write-Host 'Ready: open http://127.0.0.1:3000   (Ctrl+C stops it)' -ForegroundColor Green
    Write-Host ''
    & $node 'frontend\scripts\serve.mjs'
}
finally {
    # Also ends a program that is reading an uploaded PDF. It continues at the next start.
    if (-not $api.HasExited) { & taskkill /PID $api.Id /T /F | Out-Null }
}
