@echo off
cd /d "%~dp0"
set "PY311=%LocalAppData%\Programs\Python\Python311\python.exe"
if exist ".venv311\Scripts\python.exe" goto install
call :find
if defined PY goto make

echo Downloading Python 3.11 ...
curl -L -f -o "%TEMP%\python311.exe" https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe || goto failed
echo Installing Python 3.11, please wait ...
"%TEMP%\python311.exe" /passive InstallAllUsers=0 PrependPath=0 Include_test=0
call :find
if not defined PY goto failed

:make
%PY% -m venv .venv311 || goto failed
:install
echo Installing libraries (first time takes a few minutes) ...
".venv311\Scripts\python.exe" -m pip install --default-timeout=300 --retries 20 -r requirements-desktop.txt || goto failed
".venv311\Scripts\python.exe" air_drawing_features.py
pause
exit /b

:failed
echo.
echo SOMETHING FAILED. Take a photo of this window.
pause
exit /b

:find
set "PY="
if exist "%PY311%" set PY="%PY311%"
if not defined PY if exist "%ProgramFiles%\Python311\python.exe" set PY="%ProgramFiles%\Python311\python.exe"
if not defined PY py -3.11 -V >nul 2>&1 && set "PY=py -3.11"
if not defined PY py -3.12 -V >nul 2>&1 && set "PY=py -3.12"
exit /b
