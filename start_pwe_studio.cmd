@echo off
setlocal
cd /d "%~dp0"
if defined PWE_PYTHON (
  "%PWE_PYTHON%" experiments\gp_forward\launch.py
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" experiments\gp_forward\launch.py
) else if exist "..\.venvs\pwe-only-review\Scripts\python.exe" (
  "..\.venvs\pwe-only-review\Scripts\python.exe" experiments\gp_forward\launch.py
) else (
  python experiments\gp_forward\launch.py
)
if errorlevel 1 (
  echo Studio could not start. See docs\STUDIO.md for environment setup.
  pause
)

