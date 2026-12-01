@echo off
cd /d "%~dp0"
echo ============================================
echo   Outside In - EmoSense AI : one-time setup
echo ============================================
where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo Python is not installed on this PC.
    echo Install "Python 3" from the Microsoft Store, then run setup.bat again.
    pause
    exit /b
)
echo.
echo [1/3] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate
echo.
echo [2/3] Updating pip...
python -m pip install --upgrade pip
echo.
echo [3/3] Installing packages (this can take 5-10 minutes)...
pip install -r requirements.txt
echo.
echo ============================================
echo   Done! Now double-click run.bat
echo ============================================
pause
