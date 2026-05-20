@echo off
echo Starting the Chatbot Brain (Background)...
start cmd /k "venv\Scripts\activate && uvicorn app:app --host 0.0.0.0 --port 8000"

echo.
echo Waiting a few seconds for the brain to wake up...
timeout /t 3 /nobreak > nul

echo.
echo Starting the Streamlit Kids Mode UI (Main)...
start cmd /k "venv\Scripts\activate && streamlit run streamlit_app.py --server.port 8080"

echo.
echo Everything is running! 
echo You can now open your browser and go to:
echo http://localhost:8080
echo.
pause
