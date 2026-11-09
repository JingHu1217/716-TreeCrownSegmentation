@echo off
title TreeCrown-Fusion - SETUP (one time, about 15 min)
cd /d "%~dp0"
set "CONDA="
for %%P in ("%LOCALAPPDATA%\anaconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniforge3") do if exist "%%~P\Scripts\activate.bat" if not defined CONDA set "CONDA=%%~P"
if not defined CONDA goto noconda
echo Using Python from: %CONDA%
call "%CONDA%\Scripts\activate.bat" "%CONDA%"
if exist "%CONDA%\envs\treecrown\python.exe" goto check
echo === Creating the treecrown environment (first time only) ===
call conda create -n treecrown python=3.11 -y
call conda activate treecrown
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r "%~dp0requirements.txt"
:check
call conda activate treecrown
python "%~dp0code\check_env.py"
if not exist "%~dp0data\features\eval_prompts.pt" echo. & echo NOTE: the data folder is missing. Put the shared "data" folder inside this folder before running your PART file.
>"%~dp0code\conda_path.txt" echo %CONDA%
pause
exit /b
:noconda
echo.
echo No Anaconda or Miniforge found on this laptop.
echo Please install Miniforge first: https://conda-forge.org/download/  (Windows installer, all defaults)
echo Then double-click SETUP.bat again.
pause
