@echo off
title Smart Traffic AI System
echo ================================
echo  Smart Traffic AI System
echo  Starting dashboard...
echo ================================
echo.

cd /d "C:\Users\Admin\Dropbox\My PC (DESKTOP-TGLL71P)\Desktop\traffic_ai_project"

call .venv\Scripts\activate.bat

echo Starting Streamlit dashboard...
echo Browser will open automatically.
echo Press Ctrl+C to stop.
echo.

python -m streamlit run ui.py

pause