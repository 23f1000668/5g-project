# 5G Network Booster AI

A complete Python-based full-stack application that uses AI to predict signal boost improvements for 5G networks. The AI model (RandomForestRegressor from scikit-learn) forecasts potential dBm improvements based on inputs like distance to the nearest tower, frequency band, user density, and current RSSI. Synthetic data is generated for training, and the project includes a Flask backend API and a responsive frontend built with HTML and Bootstrap.

## Features
- **AI Model**: Trained on 1000 synthetic 5G samples simulating real-world scenarios (sub-6GHz/mmWave, urban/rural densities).
- **Prediction Logic**: Predicts boost in 0-30 dBm range; provides explanations (e.g., "Excellent boost potential!").
- **Backend API**: Flask server with /health (GET) and /predict (POST) endpoints.
- **Frontend**: Bootstrap-powered web interface for inputting parameters and viewing results (server-rendered with Jinja2).
- **Evaluation**: Model metrics (MSE ~5.1, R² ~0.91), feature importance plots, and prediction vs. actual scatter plot.
- **Testing**: Includes API tests via test_predict.py; handles errors (missing fields, invalid inputs).

## Project Structure
```
e:/python/5gproject/
├── requirements.txt          # Dependencies
├── data_generation.py        # Generates synthetic 5g_data.csv
├── train_model.py            # Trains and saves model.pkl, scaler.pkl; generates plots
├── model.py                  # Loads model and predicts
├── app.py                    # Flask app with API and frontend routes
├── run.py                    # Orchestrates data gen, training, server start
├── test_predict.py           # Tests API endpoints
├── templates/
│   └── index.html            # Bootstrap frontend form and results display
├── README.md                 # This file
├── TODO.md                   # Task tracking (all completed)
├── 5g_data.csv               # Generated dataset (after running)
├── model.pkl                 # Trained model (after running)
├── scaler.pkl                # Feature scaler (after running)
├── predictions_vs_actual.png # Model evaluation plot
└── feature_importances.png   # Feature importance plot
```

## Setup
1. **Environment**: Python 3.11+ recommended. Create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate  # Windows
   # source venv/bin/activate  # macOS/Linux
   ```

2. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```

3. **Run the Project**:
   ```
   python run.py
   ```
   - Generates synthetic data if missing.
   - Trains the model if missing (outputs metrics to console, saves plots).
   - Starts Flask server on http://localhost:5000.

   Alternatively, run components separately:
   - `python data_generation.py`
   - `python train_model.py`
   - `python app.py`

## Usage
### Frontend (Web Interface)
- Open http://localhost:5000 in your browser.
- Fill the form:
  - Distance to Nearest Tower: 0.1-10 km
  - Frequency Band: 2.5, 3.5, or 28 GHz
  - User Density: 10-200 per sq km
  - Current RSSI: -100 to -50 dBm
- Click "Predict Boost" to get AI results (predicted dBm improvement, explanation, echoed inputs).

Example: For distance=1km, 3.5GHz, 50 users, RSSI=-80dBm → ~21.68 dBm boost ("Excellent potential!").

### API (JSON)
- **Health Check**: `GET http://localhost:5000/health`
  - Response: `{"status": "healthy", "message": "5G Network Booster AI API is running"}`
- **Predict**: `POST http://localhost:5000/predict`
  - Body: `{"distance_km": 1.0, "frequency_ghz": 3.5, "density_users": 50, "current_rssi": -80}`
  - Response: `{"predicted_boost_dbm": 21.68, "explanation": "...", "input_features": {...}}`

Test API: `python test_predict.py`

### Testing
- Happy path: Verified via test_predict.py (21.68 dBm prediction).
- Errors: Missing fields → 400; Invalid types → 500.
- Edges: Extreme inputs (e.g., 10km, 28GHz, 200 users, -100dBm) → 0.49 dBm ("Limited boost").
- Frontend: Form validation (Bootstrap), server-rendered results.
- Model: R²=0.9051, MSE=5.1094; plots show strong performance.

## Model Details
- **Features**: distance_km, frequency_ghz, density_users, current_rssi
- **Target**: boost_dbm (simulated: base 20 - distance*2 + freq factor - density/100 + RSSI factor + noise)
- **Training**: 80/20 split, StandardScaler, 100 estimators.
- **Top Features**: distance_km and current_rssi (from importance plot).
- **Data**: Synthetic (numpy.random); replace with real 5G logs for production.

## Limitations & Extensions
- Synthetic data for demo; integrate real datasets (e.g., from Kaggle 5G logs).
- Add more features (e.g., terrain, weather) or advanced models (e.g., Neural Networks via TensorFlow).
- Deploy: Use Gunicorn/NGINX for production; Dockerize for scalability.
- No authentication; add for secure API use.

## License
MIT License - Feel free to use and modify.

For issues or contributions, reference GitHub 5G AI repos like albertoiq/5g-ml for inspiration.
