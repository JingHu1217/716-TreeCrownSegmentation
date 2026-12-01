@echo off
title Automatic mode + RGB cues (about 2-3 hours) - keep window open, drive + charger plugged in, sleep off
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
if not exist "..\data\features\eval_points.pt" ("%PY%" ..\tool\make_eval_points.py)
echo. & echo ===== Step 1 of 2: the Sept 2 point model (skipped if it already exists) =====
if exist "..\data\results\P_sept02_s0\best.pt" (echo already trained - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_sept02_s0 --fusion none --prompt point --seed 0)
if not exist "..\data\results\P_sept02_s0\best.pt" (echo The point model is missing - tell Claude. & pause & exit /b)
echo. & echo ===== Step 2 of 2: automatic mode, runs R0 to R5 (tuned on validation, scored once on test) =====
"%PY%" ..\tool\auto_cues.py
echo.
echo ALL DONE - tell Claude. Results: data\results\auto_cues\test_summary.csv
pause
