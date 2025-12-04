import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import matplotlib.pyplot as plt

def train_5g_booster_model(data_path='5g_data.csv', model_path='model.pkl', algorithm_model_path='algorithm_model.pkl'):
    """
    Train the RandomForestRegressor model for 5G signal boost prediction and RandomForestClassifier for algorithm recommendation.

    Features: distance_km, frequency_ghz, density_users, current_rssi
    Targets: boost_dbm (regression), algorithm (classification)
    """
    # Load data
    data = pd.read_csv(data_path)
    print(f"Loaded {len(data)} samples from {data_path}")
    print(data.describe())

    # Prepare features and targets
    feature_columns = ['distance_km', 'frequency_ghz', 'density_users', 'current_rssi']
    X = data[feature_columns]
    y_boost = data['boost_dbm']
    y_algorithm = data['algorithm']

    # Encode algorithm labels
    label_encoder = LabelEncoder()
    y_algorithm_encoded = label_encoder.fit_transform(y_algorithm)

    # Split the data
    X_train, X_test, y_boost_train, y_boost_test, y_alg_train, y_alg_test = train_test_split(
        X, y_boost, y_algorithm_encoded, test_size=0.2, random_state=42
    )

    # Scale features (optional but improves performance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train boost model (regression)
    boost_model = RandomForestRegressor(n_estimators=100, random_state=42)
    boost_model.fit(X_train_scaled, y_boost_train)

    # Train algorithm model (classification)
    algorithm_model = RandomForestClassifier(n_estimators=100, random_state=42)
    algorithm_model.fit(X_train_scaled, y_alg_train)

    # Predict on test set
    y_boost_pred = boost_model.predict(X_test_scaled)
    y_alg_pred = algorithm_model.predict(X_test_scaled)

    # Evaluate boost model
    mse = mean_squared_error(y_boost_test, y_boost_pred)
    r2 = r2_score(y_boost_test, y_boost_pred)
    print("Boost Model Evaluation:")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")

    # Evaluate algorithm model
    accuracy = accuracy_score(y_alg_test, y_alg_pred)
    print("Algorithm Model Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")

    # Plot predictions vs actual for boost
    plt.figure(figsize=(8, 6))
    plt.scatter(y_boost_test, y_boost_pred, alpha=0.5)
    plt.plot([y_boost_test.min(), y_boost_test.max()], [y_boost_test.min(), y_boost_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Boost (dBm)')
    plt.ylabel('Predicted Boost (dBm)')
    plt.title('Predicted vs Actual Signal Boost')
    plt.savefig('predictions_vs_actual.png')
    plt.close()

    # Plot feature importances for boost model
    importances = boost_model.feature_importances_
    feature_names = feature_columns
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances (Boost Model)")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig('feature_importances.png')
    plt.close()

    # Save models, scaler, and label encoder
    joblib.dump(boost_model, model_path)
    joblib.dump(algorithm_model, algorithm_model_path)
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    print(f"Models and scaler saved to {model_path}, {algorithm_model_path}, scaler.pkl, and label_encoder.pkl")

    return boost_model, algorithm_model, scaler, label_encoder

if __name__ == "__main__":
    # Note: Run data_generation.py first to create 5g_data.csv
    train_5g_booster_model()
