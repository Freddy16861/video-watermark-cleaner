@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0.project-launcher\server.ps1" -Action Start
if errorlevel 1 (
  if not defined PROJECT_LAUNCHER_NONINTERACTIVE pause
  exit /b 1
)
