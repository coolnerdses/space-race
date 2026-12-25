@echo off
rem Starts ORBITAL. The Python environment lives in your home folder because
rem compiled libraries fail to load from very long paths on Windows.
setlocal
set "VENV=%USERPROFILE%\.orbital\venv"
cd /d "%~dp0"
if not exist "%VENV%\Scripts\python.exe" (
    echo Setting up ORBITAL for the first time. This downloads its libraries from PyPI...
    python -m venv "%VENV%" || goto :fail
)
"%VENV%\Scripts\python.exe" -c "import numba, moderngl, glfw, imgui_bundle, OpenGL" 2>nul || (
    "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail
)
"%VENV%\Scripts\python.exe" -m orbital %*
if errorlevel 1 goto :fail
exit /b 0
:fail
echo.
echo ORBITAL could not start. See the message above. Python 3.11 or newer is required.
pause
exit /b 1
