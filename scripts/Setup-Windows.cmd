@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0Setup-Windows.ps1"
if errorlevel 1 echo Setup did not complete. See the message above.
pause
