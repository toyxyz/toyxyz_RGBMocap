@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist "runtime\python.exe" (
  echo Run install.cmd first.
  pause
  exit /b 1
)
echo Experimental Intel Arc GPU setup. Close RGB MoCap before continuing.
echo It replaces the shared runtime's CUDA PyTorch with the Intel GPU build of the same release.
echo GVHMR, HTD Refine, FootMR and HandFlow run on Intel GPUs; other models still need NVIDIA.
echo Run install.cmd --verify-all to return to CUDA. Rerun this setup after update.cmd.
choice /c YN /n /m "Continue? [Y/N] "
if not "%errorlevel%"=="1" exit /b 1
"runtime\python.exe" -I -X utf8 -B tools\setup_intel_arc.py
set "arc_result=%errorlevel%"
pause
exit /b %arc_result%
