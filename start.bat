@echo off
setlocal
cd /d "%~dp0"
rem Change this line if your conda environment has a different name.
set "ENV_NAME=data_analysis"

set "CONDA_BAT="
for %%R in ("D:\anaconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3") do (
    if not defined CONDA_BAT if exist "%%~R\condabin\conda.bat" set "CONDA_BAT=%%~R\condabin\conda.bat"
)
if not defined CONDA_BAT (
    echo [ERROR] conda was not found in the usual folders.
    echo Open Anaconda Prompt and run the commands in README.md instead.
    pause
    exit /b 1
)
call "%CONDA_BAT%" activate %ENV_NAME%
if errorlevel 1 (
    echo [ERROR] Cannot activate the conda environment "%ENV_NAME%".
    echo Create it first, see README.md.
    pause
    exit /b 1
)
echo Starting Statistical Graphical Analysis. Close this window to stop the application.
python -m streamlit run app.py
pause
