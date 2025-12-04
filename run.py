from data_generation import generate_synthetic_5g_data
from train_model import train_5g_booster_model
from app import app
import os

if __name__ == "__main__":
    print("Starting 5G Network Booster AI Project...")
    
    # Step 1: Generate synthetic data if not exists
    if not os.path.exists('5g_data.csv'):
        print("Generating synthetic 5G data...")
        generate_synthetic_5g_data()
    else:
        print("5g_data.csv already exists, skipping generation.")
    
    # Step 2: Train model if not exists
    if not os.path.exists('model.pkl'):
        print("Training the AI model...")
        train_5g_booster_model()
    else:
        print("model.pkl already exists, skipping training.")
    
    # Step 3: Start Flask API server
    print("Starting Flask API server on http://localhost:5000")
    print("Endpoints: /health (GET), /predict (POST)")
    app.run(host='0.0.0.0', port=5000, debug=True)
