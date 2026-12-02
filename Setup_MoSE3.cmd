@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist "runtime_exmr\python.exe" (
  echo Run install.cmd first.
  pause
  exit /b 1
)
echo Optional MoSE3 source setup. Close RGB MoCap before continuing.
echo This reuses ExMR Python. Download the MoSE3 model files from Model Manager.
"runtime_exmr\python.exe" -I -X utf8 -B tools\setup_mose3.py
set "mose3_result=%errorlevel%"
pause
exit /b %mose3_result%
