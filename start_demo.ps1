# Starts the backend and the frontend, each in its own window.
# Run from the project folder:  .\start_demo.ps1
$root = $PSScriptRoot

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; .\.venv\Scripts\Activate.ps1; uvicorn app.api.main:app --reload"

Start-Sleep -Seconds 6

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; .\.venv\Scripts\Activate.ps1; `$env:OBSERVATORY_API_URL = 'http://127.0.0.1:8000/analyze'; streamlit run frontend/app.py"

Write-Host "Started. Backend: http://127.0.0.1:8000/docs   Frontend: the Streamlit page that opens in your browser."
