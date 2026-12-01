@echo off
cd /d "%~dp0"
if not exist venv (
    echo Please double-click setup.bat first.
    pause
    exit /b
)
call venv\Scripts\activate
echo Starting Outside In - EmoSense AI...
echo Keep this window open. Close it to stop the app.
echo If it asks for an Email, just press Enter.
streamlit run app.py
pause
