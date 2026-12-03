@echo off
title Plain SAM, automatic mode, on the TEST tiles (about 3-5 min)
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
"%PY%" ..\tool\auto_cues.py --pilot --runs R0 --split test --label _plain_test
echo.
echo DONE - tell Claude. Results: data\results\auto_cues\pilot_summary_plain_test.csv
pause
