@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 run_demo.py %*
    goto done
)
py -3.11 -V >nul 2>&1
if not errorlevel 1 (
    py -3.11 -X utf8 run_demo.py %*
    goto done
)
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
    py -3.12 -X utf8 run_demo.py %*
    goto done
)
python -V >nul 2>&1
if errorlevel 1 (
    echo Install 64-bit Python 3.11 from https://www.python.org/downloads/ and enable Add Python to PATH.
    pause
    exit /b 1
)
python -X utf8 run_demo.py %*
:done
set result=%errorlevel%
popd
if not "%result%"=="0" pause
exit /b %result%
