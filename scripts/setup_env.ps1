# Windows için ortam kurulumu. Kullanım (PowerShell): powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path venv)) { py -3 -m venv venv }
& .\venv\Scripts\python.exe -m pip install -q --upgrade pip
& .\venv\Scripts\python.exe -m pip install -q -r requirements.txt
New-Item -ItemType Directory -Force -Path data\videos, models\weights, results\metrics, results\figures, results\videos | Out-Null
if (-not (Test-Path .env)) { "ROBOFLOW_API_KEY=" | Out-File -Encoding utf8 .env }
& .\venv\Scripts\python.exe -c "import torch,ultralytics;print('ultralytics',ultralytics.__version__,'| cuda:',torch.cuda.is_available())"
Get-Date | Out-File venv\.kurulum_tamam
Write-Host "KURULUM TAMAM. Aktiflestirmek icin: venv\Scripts\activate"
