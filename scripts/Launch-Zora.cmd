@echo off
cd /d "%~dp0"
if exist "ZoraAITrainer-windows-x64.exe" (
  "ZoraAITrainer-windows-x64.exe" quickstart
) else if exist "ZoraAITrainer-windows-arm64.exe" (
  "ZoraAITrainer-windows-arm64.exe" quickstart
) else if exist "ZoraAITrainer.exe" (
  "ZoraAITrainer.exe" quickstart
) else (
  echo Extract the full Zora ZIP first.
  pause
  exit /b 1
)
if errorlevel 1 pause
