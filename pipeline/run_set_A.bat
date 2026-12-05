@echo off
rem Set A (denser prompts): same commands as run_set_A.sh, for Windows.
rem Run from the repository folder in an environment with requirements.txt installed.
rem Step 1 needs ArcGIS Pro's Python (arcpy):  python pipeline\step1_make_tiles.py
if "%TREECROWN_ROOT%"=="" (echo Set TREECROWN_ROOT to the data folder first, e.g.  set TREECROWN_ROOT=D:\QuebecTrees & exit /b 1)
set "R=%TREECROWN_ROOT%"
python pipeline\step2_save_sam_features.py "%R%" || exit /b 1
python pipeline\step3_make_fixed_test_points.py "%R%" || exit /b 1
for %%S in (0 1 2) do (
  python pipeline\step4_finetune_mask_decoder.py --name P_sept02_s%%S --fusion none --prompt point --seed %%S || exit /b 1
)
python pipeline\step5_run_automatic_mode.py --pilot --runs R0 --split test --label _plain_test || exit /b 1
python pipeline\step5_run_automatic_mode.py --pilot --runs R0f --head "%R%\results\P_sept02_s0\best.pt" --grid_step 32 --split test --label _test || exit /b 1
python pipeline\step5_run_automatic_mode.py --pilot --runs R0f --head "%R%\results\P_sept02_s0\best.pt" --grid_step 16 --split test --label _dense_test || exit /b 1
for %%S in (1 2) do (
  python pipeline\step5_run_automatic_mode.py --pilot --runs R0f --head "%R%\results\P_sept02_s%%S\best.pt" --grid_step 32 --split test --label _s%%S_test || exit /b 1
  python pipeline\step5_run_automatic_mode.py --pilot --runs R0f --head "%R%\results\P_sept02_s%%S\best.pt" --grid_step 16 --split test --label _s%%S_dense_test || exit /b 1
)
echo Done. Outputs: %R%\results\auto_cues\
