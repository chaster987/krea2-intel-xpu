@echo off
REM Activate Intel XPU Python environment for Windows 11 (PyTorch XPU + Triton-XPU)
REM IMPORTANT: Loads VS 2022 vcvars64.bat (cl.exe for Triton-XPU) WITHOUT Intel oneAPI setvars.bat
REM to avoid oneAPI vs PyTorch bundled SYCL runtime DLL conflicts!
REM Override paths with KREA2_VENV and KREA2_CACHE_DIR environment variables if desired.

for %%I in ("%~dp0..") do set "KREA2_REPO=%%~fI"

if not defined KREA2_CACHE_DIR (
    if exist "D:\krea2-xpu-cache" (
        set "KREA2_CACHE_DIR=D:\krea2-xpu-cache"
    ) else (
        set "KREA2_CACHE_DIR=%KREA2_REPO%\.cache"
    )
)
if not defined KREA2_VENV (
    if exist "D:\krea2-xpu-env\Scripts\activate.bat" (
        set "KREA2_VENV=D:\krea2-xpu-env"
    ) else (
        set "KREA2_VENV=%KREA2_REPO%\.venv"
    )
)

if not exist "%KREA2_CACHE_DIR%\tmp" mkdir "%KREA2_CACHE_DIR%\tmp" >nul 2>&1
set "UV_CACHE_DIR=%KREA2_CACHE_DIR%\uv"
set "PIP_CACHE_DIR=%KREA2_CACHE_DIR%\pip"
set "TMP=%KREA2_CACHE_DIR%\tmp"
set "TEMP=%KREA2_CACHE_DIR%\tmp"
set "TRITON_CACHE_DIR=%KREA2_CACHE_DIR%\triton"
set "TORCHINDUCTOR_CACHE_DIR=%KREA2_CACHE_DIR%\inductor"
set "HF_HOME=%KREA2_CACHE_DIR%\hf"
set "TORCH_HOME=%KREA2_CACHE_DIR%\torch"
set "PYTHONPATH=%KREA2_REPO%;%PYTHONPATH%"

if /I "%~1"=="runtime" goto runtime
for %%E in (BuildTools Community Professional Enterprise) do (
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
        goto runtime
    )
    if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
        goto runtime
    )
)

:runtime
if exist "%KREA2_VENV%\Scripts\activate.bat" (
    call "%KREA2_VENV%\Scripts\activate.bat"
    set "KREA2_PYTHON=%KREA2_VENV%\Scripts\python.exe"
)
echo [krea2-intel-xpu] Activated %KREA2_VENV% (caches in %KREA2_CACHE_DIR%).

if exist "%KREA2_CACHE_DIR%\include\level_zero\ze_api.h" set "INCLUDE=%KREA2_CACHE_DIR%\include;%INCLUDE%"
if exist "%KREA2_CACHE_DIR%\include\ze_loader.lib" set "LIB=%KREA2_CACHE_DIR%\include;%LIB%"
