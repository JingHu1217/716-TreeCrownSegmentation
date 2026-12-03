@echo off
title Final checks: test tiles, copy test, 2 more seeds (about 7.5 hours - run overnight; keep window open, drive + charger in, sleep off)
cd /d "%~dp0code"
if not exist conda_path.txt (echo Please run SETUP.bat first. & pause & exit /b)
if not exist "..\data\tiles\tiles.csv" (echo The data folder is missing. & pause & exit /b)
set /p CONDA=<conda_path.txt
set "PY=%CONDA%\envs\treecrown\python.exe"
set PYTHONUNBUFFERED=1
set "RES=..\data\results"
if not exist "%RES%\P_sept02_s0\best.pt" (echo P_sept02_s0 is missing. & pause & exit /b)
if not exist "%RES%\P_taf_s0\best.pt" (echo P_taf_s0 is missing: run NEXT_TESTS.bat first. & pause & exit /b)

echo. & echo ===== PART 1 of 3: TEST tiles, seed-0 models (about 30 min) =====
call :eval _test           P_sept02_s0 32 test
call :eval _dense_test     P_sept02_s0 16 test
call :eval _taf_test       P_taf_s0    32 test
call :eval _taf_dense_test P_taf_s0    16 test

echo. & echo ===== PART 2 of 3: COPY TEST - TAF fed Sept 2 twice (train about 70 min, then about 30 min) =====
call :train P_tafcopy_s0 --fusion taf --second sept02 --seed 0
call :eval _copy                 P_tafcopy_s0 32 val
call :eval _copy_dense           P_tafcopy_s0 16 val
call :eval _copy_test            P_tafcopy_s0 32 test
call :eval _copy_dense_test      P_tafcopy_s0 16 test

echo. & echo ===== PART 3 of 3: two more training runs (seeds 1, 2) of both models (about 85 min each, 4 runs) =====
for %%S in (1 2) do (
  call :train P_sept02_s%%S --fusion none --seed %%S
  call :eval _s%%S_test           P_sept02_s%%S 32 test
  call :eval _s%%S_dense_test     P_sept02_s%%S 16 test
  call :train P_taf_s%%S --fusion taf --seed %%S
  call :eval _taf_s%%S_test       P_taf_s%%S 32 test
  call :eval _taf_s%%S_dense_test P_taf_s%%S 16 test
)

echo.
echo ALL DONE - tell Claude. Results: data\results\auto_cues\pilot_summary_*.csv
pause
exit /b

:train
REM %1 = run name, rest = settings. Skipped if already finished.
if exist "%RES%\%1\summary.csv" (echo %1 already trained - skipped & exit /b)
echo --- training %1 ---
"%PY%" ..\tool\train_fusion_points_fine.py --name %* --prompt point
exit /b

:eval
REM %1 = label, %2 = model, %3 = click spacing (32 = 1.6 m, 16 = 0.8 m), %4 = val or test. Skipped if already done.
if exist "%RES%\auto_cues\pilot_summary%1.csv" (echo %1 already done - skipped & exit /b)
if not exist "%RES%\%2\best.pt" (echo %2 is missing - %1 skipped & exit /b)
echo --- automatic mode %1 ---
"%PY%" ..\tool\auto_cues.py --pilot --runs R0f --head %RES%\%2\best.pt --grid_step %3 --split %4 --label %1
exit /b
