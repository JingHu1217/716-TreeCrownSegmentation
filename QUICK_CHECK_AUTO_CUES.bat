@echo off
title QUICK CHECK - automatic mode + RGB cues, 3 runs with the fine-tuned point model on validation tiles (about 15 min)
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
if not exist "..\data\results\P_sept02_s0\best.pt" (echo The Sept 2 point model is missing: run TRAIN_SEPT2_POINT_MODEL.bat first. & pause & exit /b)
"%PY%" ..\tool\auto_cues.py --pilot --runs R0f,R6,R7
echo.
echo QUICK CHECK DONE - tell Claude. Results: data\results\auto_cues\pilot_summary.csv
pause
