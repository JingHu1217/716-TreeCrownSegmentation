@echo off
title PART B (3 runs + late fusion, about 4 hours) - keep this window open, laptop plugged in
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
echo. & echo ===== Run 1 of 4: L1_late =====
if exist "..\data\results\L1_late\summary.csv" (echo already finished - skipped) else ("%PY%" late_fusion.py )
echo. & echo ===== Run 2 of 4: F5_attn =====
if exist "..\data\results\F5_attn\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F5_attn --fusion attn)
echo. & echo ===== Run 3 of 4: F6b_taf_aux =====
if exist "..\data\results\F6b_taf_aux\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F6b_taf_aux --fusion taf --aux 0.1)
echo. & echo ===== Run 4 of 4: F7_taf_ms =====
if exist "..\data\results\F7_taf_ms\summary.csv" (echo already finished - skipped) else ("%PY%" train_fusion.py --name F7_taf_ms --fusion taf_ms)
echo.
echo ALL DONE. Your results are in the folder data\results  - zip that folder and share it.
pause
