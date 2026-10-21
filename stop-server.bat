@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0.project-launcher\server.ps1" -Action Stop
if errorlevel 1 (
  echo.
  echo Stop failed. Check the message above.
  if /i not "%PROJECT_LAUNCHER_NONINTERACTIVE%"=="1" pause
  exit /b 1
)
exit /b 0
