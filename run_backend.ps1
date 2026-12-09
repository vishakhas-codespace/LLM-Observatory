# Starts the backend + landing page in ONE window, without auto-reload (so saving files can't restart it).
# Run from the project folder:  .\run_backend.ps1
# Then open: http://127.0.0.1:8000
$root = $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Cannot find $py" -ForegroundColor Red
    Write-Host "Create the virtual environment first, or run this script from the project folder."
    Read-Host "Press Enter to close"
    exit 1
}

# Free port 8000 if an old backend is still holding it.
$busy = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $busy) {
    $p = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
    if ($p) {
        Write-Host "Port 8000 was in use by '$($p.ProcessName)' (PID $($p.Id)). Stopping it." -ForegroundColor Yellow
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
}
if ($busy) { Start-Sleep -Seconds 2 }

Write-Host "Starting backend on http://127.0.0.1:8000  (Ctrl+C to stop)" -ForegroundColor Green
& $py -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000

# Only reached if the server stops. Keep the window open so the error stays readable.
Write-Host ""
Write-Host "The backend stopped (exit code $LASTEXITCODE). Read the error above." -ForegroundColor Red
Read-Host "Press Enter to close"
