import joblib
import numpy as np

def load_5g_model(model_path='model.pkl', algorithm_model_path='algorithm_model.pkl', scaler_path='scaler.pkl', label_encoder_path='label_encoder.pkl'):
    boost_model = joblib.load(model_path)
    algorithm_model = joblib.load(algorithm_model_path)
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(label_encoder_path)
    return boost_model, algorithm_model, scaler, label_encoder

def predict_boost_and_algorithm(boost_model, algorithm_model, scaler, label_encoder, features):
    if isinstance(features, dict):
        feature_array = np.array([[features['distance_km'], features['frequency_ghz'],
                                   features['density_users'], features['current_rssi']]])
    else:
        feature_array = np.array([features])

    features_scaled = scaler.transform(feature_array)

    predicted_boost = boost_model.predict(features_scaled)[0]

    predicted_algorithm_encoded = algorithm_model.predict(features_scaled)[0]
    predicted_algorithm = label_encoder.inverse_transform([predicted_algorithm_encoded])[0]

    return round(predicted_boost, 2), predicted_algorithm

if __name__ == "__main__":
    boost_model, algorithm_model, scaler, label_encoder = load_5g_model()
    sample_features = {
        'distance_km': 1.0,
        'frequency_ghz': 3.5,
        'density_users': 50,
        'current_rssi': -80
    }
    boost, algorithm = predict_boost_and_algorithm(boost_model, algorithm_model, scaler, label_encoder, sample_features)
    print(f"Predicted boost for sample: {boost} dBm, Recommended algorithm: {algorithm}")
