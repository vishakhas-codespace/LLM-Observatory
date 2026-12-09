# Starts ONLY the frontend (Streamlit) and connects it to the running backend.
# Run in a NEW PowerShell tab from the project folder:  .\run_frontend.ps1
$root = $PSScriptRoot
Set-Location $root
$env:OBSERVATORY_API_URL = "http://127.0.0.1:8000/analyze"
Write-Host "Frontend connecting to $env:OBSERVATORY_API_URL"
Write-Host "Open: http://localhost:8533"
& "$root\.venv\Scripts\python.exe" -m streamlit run frontend/app.py --server.port 8533 --server.headless true --browser.gatherUsageStats false
