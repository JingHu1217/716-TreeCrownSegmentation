@echo off
title Experiment 3 - fusion on the 0.2 m grid, BOX prompt, seed 0 (about 9 hours) - keep window open, drive + charger plugged in, sleep off
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
echo. & echo ===== Run 1 of 7: B3_sept02_s0 =====
if exist "..\data\results\B3_sept02_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_sept02_s0 --fusion none --prompt box --seed 0)
echo. & echo ===== Run 2 of 7: B3_avg_fine_s0 =====
if exist "..\data\results\B3_avg_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_avg_fine_s0 --fusion avg_fine --prompt box --seed 0)
echo. & echo ===== Run 3 of 7: B3_concat_fine_s0 =====
if exist "..\data\results\B3_concat_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_concat_fine_s0 --fusion concat_fine --prompt box --seed 0)
echo. & echo ===== Run 4 of 7: B3_diff_fine_s0 =====
if exist "..\data\results\B3_diff_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_diff_fine_s0 --fusion diff_fine --prompt box --seed 0)
echo. & echo ===== Run 5 of 7: B3_taf_fine_s0 =====
if exist "..\data\results\B3_taf_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_taf_fine_s0 --fusion taf_fine --prompt box --seed 0)
echo. & echo ===== Run 6 of 7: B3_attn_fine_s0 =====
if exist "..\data\results\B3_attn_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_attn_fine_s0 --fusion attn_fine --prompt box --seed 0)
echo. & echo ===== Run 7 of 7: B3_taf_aux_fine_s0 =====
if exist "..\data\results\B3_taf_aux_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name B3_taf_aux_fine_s0 --fusion taf_fine --aux 0.1 --prompt box --seed 0)
echo.
echo ALL DONE - tell Claude. (7 runs)
pause
