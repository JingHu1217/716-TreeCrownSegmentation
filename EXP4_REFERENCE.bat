@echo off
title Experiment 4 reference - Sept 2 only, POINT prompt, seeds 0-2 (about 4 hours)
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
if not exist "..\data\features\eval_points.pt" ("%PY%" ..\tool\make_eval_points.py)
echo. & echo ===== Run 1 of 3: P_sept02_s0 =====
if exist "..\data\results\P_sept02_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_sept02_s0 --fusion none --prompt point --seed 0)
echo. & echo ===== Run 2 of 3: P_sept02_s1 =====
if exist "..\data\results\P_sept02_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_sept02_s1 --fusion none --prompt point --seed 1)
echo. & echo ===== Run 3 of 3: P_sept02_s2 =====
if exist "..\data\results\P_sept02_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_sept02_s2 --fusion none --prompt point --seed 2)
echo.
echo ALL DONE - tell Claude.
pause
