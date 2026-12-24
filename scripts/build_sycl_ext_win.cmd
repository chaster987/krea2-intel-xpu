@echo off
REM Build native SYCL 2020 + Intel oneDNN (Xe3 ptl-h AOT by default) PyTorch XPU extension `_krea2_xpu_sycl.pyd`
REM Override paths/target with KREA2_VENV, KREA2_CACHE_DIR, and KREA2_AOT_DEVICE (default: ptl-h).

setlocal
for %%I in ("%~dp0..") do set "REPO=%%~fI"

if not defined KREA2_CACHE_DIR (
    if exist "D:\krea2-xpu-cache" (
        set "KREA2_CACHE_DIR=D:\krea2-xpu-cache"
    ) else (
        set "KREA2_CACHE_DIR=%REPO%\.cache"
    )
)
if not defined KREA2_VENV (
    if exist "D:\krea2-xpu-env\Scripts\python.exe" (
        set "KREA2_VENV=D:\krea2-xpu-env"
    ) else if exist "%REPO%\.venv\Scripts\python.exe" (
        set "KREA2_VENV=%REPO%\.venv"
    )
)
if not defined KREA2_AOT_DEVICE set "KREA2_AOT_DEVICE=ptl-h"

if not exist "%KREA2_CACHE_DIR%\tmp" mkdir "%KREA2_CACHE_DIR%\tmp" >nul 2>&1
set "TMP=%KREA2_CACHE_DIR%\tmp"
set "TEMP=%KREA2_CACHE_DIR%\tmp"

for %%E in (BuildTools Community Professional Enterprise) do (
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
        goto vs_done
    )
    if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
        goto vs_done
    )
)
:vs_done
if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul 2>&1
) else (
    echo [build] ERROR: Intel oneAPI setvars.bat not found. Install Intel oneAPI Base Toolkit first.
    exit /b 1
)

set "PY_EXE=python"
if defined KREA2_VENV if exist "%KREA2_VENV%\Scripts\python.exe" set "PY_EXE=%KREA2_VENV%\Scripts\python.exe"

for /f "delims=" %%I in ('call "%PY_EXE%" -c "import os, torch; print(os.path.dirname(torch.__file__))"') do set "TORCH_DIR=%%I"
for /f "delims=" %%I in ('call "%PY_EXE%" -c "import sysconfig; print(sysconfig.get_path('include'))"') do set "PY_INC=%%I"
for /f "delims=" %%I in ('call "%PY_EXE%" -c "import os, sys; v=sys.version_info; print(os.path.join(sys.base_prefix, 'libs', f'python{v.major}{v.minor}.lib'))"') do set "PY_LIB=%%I"
if not defined TORCH_DIR (echo [build] ERROR: failed to locate PyTorch from %PY_EXE% & exit /b 1)
if not defined PY_INC (echo [build] ERROR: failed to locate Python include dir from %PY_EXE% & exit /b 1)
if not exist "%PY_LIB%" (echo [build] ERROR: Python import library not found: %PY_LIB% & exit /b 1)
if not defined DNNLROOT (echo [build] ERROR: DNNLROOT not set by oneAPI setvars.bat & exit /b 1)
set "OUT_PYD=%REPO%\krea2_intel_xpu\_krea2_xpu_sycl.pyd"

echo [build] Compiling _krea2_xpu_sycl.pyd with icpx -fsycl -Xs "-device %KREA2_AOT_DEVICE%" + oneDNN...
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device %KREA2_AOT_DEVICE%" -O3 -shared ^
    -std=c++20 -Wno-ignored-attributes -DTORCH_API_INCLUDE_EXTENSION_H ^
    -I"%PY_INC%" ^
    -I"%TORCH_DIR%\include" ^
    -I"%TORCH_DIR%\include\torch\csrc\api\include" ^
    -I"%DNNLROOT%\include" ^
    "%REPO%\sycl\torch_xpu_binding.cpp" ^
    "%DNNLROOT%\lib\dnnl.lib" ^
    "%TORCH_DIR%\lib\c10.lib" ^
    "%TORCH_DIR%\lib\c10_xpu.lib" ^
    "%TORCH_DIR%\lib\torch.lib" ^
    "%TORCH_DIR%\lib\torch_cpu.lib" ^
    "%TORCH_DIR%\lib\torch_xpu.lib" ^
    "%TORCH_DIR%\lib\torch_python.lib" ^
    "%PY_LIB%" ^
    -o "%OUT_PYD%"

if errorlevel 1 (
    echo [build] FAILED!
    exit /b 1
)
echo [build] SUCCESS: %OUT_PYD%
dir "%OUT_PYD%"
