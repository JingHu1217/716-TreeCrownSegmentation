@echo off
title Experiment 4 - fusion on the 0.2 m grid, POINT prompt, seeds 0-2 - keep window open, drive + charger plugged in, sleep off
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
if not exist "..\data\features\eval_points.pt" ("%PY%" ..\tool\make_eval_points.py)
echo. & echo ===== Run 1 of 18: P_avg_fine_s0 =====
if exist "..\data\results\P_avg_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_avg_fine_s0 --fusion avg_fine --prompt point --seed 0)
echo. & echo ===== Run 2 of 18: P_concat_fine_s0 =====
if exist "..\data\results\P_concat_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_concat_fine_s0 --fusion concat_fine --prompt point --seed 0)
echo. & echo ===== Run 3 of 18: P_diff_fine_s0 =====
if exist "..\data\results\P_diff_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_diff_fine_s0 --fusion diff_fine --prompt point --seed 0)
echo. & echo ===== Run 4 of 18: P_taf_fine_s0 =====
if exist "..\data\results\P_taf_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_taf_fine_s0 --fusion taf_fine --prompt point --seed 0)
echo. & echo ===== Run 5 of 18: P_attn_fine_s0 =====
if exist "..\data\results\P_attn_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_attn_fine_s0 --fusion attn_fine --prompt point --seed 0)
echo. & echo ===== Run 6 of 18: P_taf_aux_fine_s0 =====
if exist "..\data\results\P_taf_aux_fine_s0\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_taf_aux_fine_s0 --fusion taf_fine --aux 0.1 --prompt point --seed 0)
echo. & echo ===== Run 7 of 18: P_avg_fine_s1 =====
if exist "..\data\results\P_avg_fine_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_avg_fine_s1 --fusion avg_fine --prompt point --seed 1)
echo. & echo ===== Run 8 of 18: P_concat_fine_s1 =====
if exist "..\data\results\P_concat_fine_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_concat_fine_s1 --fusion concat_fine --prompt point --seed 1)
echo. & echo ===== Run 9 of 18: P_diff_fine_s1 =====
if exist "..\data\results\P_diff_fine_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_diff_fine_s1 --fusion diff_fine --prompt point --seed 1)
echo. & echo ===== Run 10 of 18: P_taf_fine_s1 =====
if exist "..\data\results\P_taf_fine_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_taf_fine_s1 --fusion taf_fine --prompt point --seed 1)
echo. & echo ===== Run 11 of 18: P_attn_fine_s1 =====
if exist "..\data\results\P_attn_fine_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_attn_fine_s1 --fusion attn_fine --prompt point --seed 1)
echo. & echo ===== Run 12 of 18: P_taf_aux_fine_s1 =====
if exist "..\data\results\P_taf_aux_fine_s1\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_taf_aux_fine_s1 --fusion taf_fine --aux 0.1 --prompt point --seed 1)
echo. & echo ===== Run 13 of 18: P_avg_fine_s2 =====
if exist "..\data\results\P_avg_fine_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_avg_fine_s2 --fusion avg_fine --prompt point --seed 2)
echo. & echo ===== Run 14 of 18: P_concat_fine_s2 =====
if exist "..\data\results\P_concat_fine_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_concat_fine_s2 --fusion concat_fine --prompt point --seed 2)
echo. & echo ===== Run 15 of 18: P_diff_fine_s2 =====
if exist "..\data\results\P_diff_fine_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_diff_fine_s2 --fusion diff_fine --prompt point --seed 2)
echo. & echo ===== Run 16 of 18: P_taf_fine_s2 =====
if exist "..\data\results\P_taf_fine_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_taf_fine_s2 --fusion taf_fine --prompt point --seed 2)
echo. & echo ===== Run 17 of 18: P_attn_fine_s2 =====
if exist "..\data\results\P_attn_fine_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_attn_fine_s2 --fusion attn_fine --prompt point --seed 2)
echo. & echo ===== Run 18 of 18: P_taf_aux_fine_s2 =====
if exist "..\data\results\P_taf_aux_fine_s2\summary.csv" (echo already finished - skipped) else ("%PY%" ..\tool\train_fusion_points_fine.py --name P_taf_aux_fine_s2 --fusion taf_fine --aux 0.1 --prompt point --seed 2)
echo.
echo ALL DONE - tell Claude. (18 runs)
pause
