@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist "runtime\python.exe" (
  echo Run install.cmd first.
  pause
  exit /b 1
)
echo FastCam optional setup for PromptHMR. Close RGB MoCap first.
echo Requires Git on PATH. FastCam reuses the installed PromptHMR runtime and models.
echo Review the upstream license before downloading:
echo https://github.com/chien90190/worldhmr-fastcam/blob/9a51161def35034bd31e27e9e78105bdab0e3ff2/LICENSE
choice /c YN /n /m "I reviewed the FastCam license and agree to its terms. Continue? [Y/N] "
if errorlevel 2 exit /b 1
if not errorlevel 1 exit /b 1
"runtime\python.exe" -I -X utf8 -B tools\setup_fastcam.py --accept-license
set "fastcam_result=%errorlevel%"
pause
exit /b %fastcam_result%
