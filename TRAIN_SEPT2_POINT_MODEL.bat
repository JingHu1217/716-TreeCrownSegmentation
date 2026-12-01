@echo off
title Train the Sept 2 point model (P_sept02_s0, about 75 min) - keep window open, drive + charger plugged in, sleep off
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
if not exist "..\data\features\eval_points.pt" ("%PY%" ..\tool\make_eval_points.py)
if exist "..\data\results\P_sept02_s0\summary.csv" (echo The Sept 2 point model is already trained - nothing to do. & pause & exit /b)
"%PY%" ..\tool\train_fusion_points_fine.py --name P_sept02_s0 --fusion none --prompt point --seed 0
echo.
echo DONE - now double-click QUICK_CHECK_AUTO_CUES.bat
pause
