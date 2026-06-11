@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
if not exist "data\raw\*.csv" (
    echo Generating sample data...
    python scripts\generate_sample_data.py
)
if not exist "models\stock_predictor.joblib" (
    echo Training models...
    python scripts\train_models.py
)
echo Starting dashboard at http://localhost:8501
streamlit run app\streamlit_app.py
