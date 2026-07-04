@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -m venv .venv || goto :error
  call ".venv\Scripts\activate.bat"
  python -m pip install --upgrade pip || goto :error
  python -m pip install -r requirements.txt || goto :error
) else (
  call ".venv\Scripts\activate.bat"
)
python main.py
exit /b %errorlevel%
:error
echo Setup failed. Install Python 3.10 or newer and try again.
pause
exit /b 1

