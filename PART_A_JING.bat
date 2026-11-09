@echo off
title PART A (4 runs, about 4 hours) - keep this window open, laptop plugged in
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
echo. & echo ===== Run 1 of 4: F2_avg =====
if exist "..\data\results\F2_avg\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F2_avg --fusion avg)
echo. & echo ===== Run 2 of 4: F3_concat =====
if exist "..\data\results\F3_concat\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F3_concat --fusion concat)
echo. & echo ===== Run 3 of 4: F4_diff =====
if exist "..\data\results\F4_diff\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F4_diff --fusion diff)
echo. & echo ===== Run 4 of 4: F6_taf =====
if exist "..\data\results\F6_taf\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F6_taf --fusion taf)
echo.
echo ALL DONE. Your results are in the folder data\results  - zip that folder and share it.
pause
