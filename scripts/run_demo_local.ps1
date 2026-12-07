# One-click local launcher for Windows Demo (Server :8000 + Client 1 :8001 + Client 2 :8002)
$Root = Split-Path -Parent $PSScriptRoot
Write-Host "Starting Federated BotnetGAT + Graph XAI Demo from $Root ..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; `$env:FL_MIN_CLIENTS='2'; python -m server.app"
Start-Sleep -Seconds 3

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; `$env:CLIENT_ID='client1'; `$env:DOMAIN_NAME='smart_home'; `$env:CLIENT_UI_PORT='8001'; `$env:TARGET_PORT='9001'; python -m edge_client.main"
Start-Sleep -Seconds 2

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; `$env:CLIENT_ID='client2'; `$env:DOMAIN_NAME='smart_factory'; `$env:CLIENT_UI_PORT='8002'; `$env:TARGET_PORT='9002'; python -m edge_client.main"

Write-Host ""
Write-Host "=== ALL 3 SERVICES LAUNCHED ===" -ForegroundColor Green
Write-Host "  Cloud Server SOC & FL UI : http://localhost:8000  (Flower gRPC :8080)"
Write-Host "  Edge Client 1 (SmartHome): http://localhost:8001  (Kali Target :9001)"
Write-Host "  Edge Client 2 (Factory)  : http://localhost:8002  (Kali Target :9002)"
