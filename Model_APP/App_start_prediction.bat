@echo off
chcp 65001 >nul
cd /d "%~dp0file"

where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
) else (
    python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
)
pause
