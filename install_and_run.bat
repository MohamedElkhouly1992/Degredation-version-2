@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo HVAC Degradation + EMS Optimizer V2 - Windows Setup
echo Recommended: 64-bit Python 3.11
echo ============================================================

where py >nul 2>nul
if %errorlevel%==0 (
  py -3.11 -c "import sys; print(sys.version)" >nul 2>nul
  if %errorlevel%==0 (
    set PYCMD=py -3.11
  ) else (
    set PYCMD=py
  )
) else (
  set PYCMD=python
)

if not exist .venv (
  echo Creating isolated virtual environment...
  %PYCMD% -m venv .venv
  if errorlevel 1 goto :error
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :error
python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo.
echo Starting Streamlit...
python -m streamlit run app.py
exit /b 0

:error
echo.
echo Setup failed. See QUICK_START.txt for troubleshooting.
pause
exit /b 1
