from flask import Flask, request, jsonify, render_template
from model import load_5g_model, predict_boost_and_algorithm
import os

app = Flask(__name__)

# Load models, scaler, and label encoder at startup
boost_model, algorithm_model, scaler, label_encoder = load_5g_model()

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            # Extract form data
            distance_km = float(request.form.get('distance_km'))
            frequency_ghz = float(request.form.get('frequency_ghz'))
            density_users = float(request.form.get('density_users'))
            current_rssi = float(request.form.get('current_rssi'))
            
            # Validate required fields
            required_fields = ['distance_km', 'frequency_ghz', 'density_users', 'current_rssi']
            missing_fields = [field for field in required_fields if request.form.get(field) is None or request.form.get(field) == '']
            if missing_fields:
                error = f'Missing required fields: {", ".join(missing_fields)}'
            else:
                # Prepare features as list in correct order
                features = [distance_km, frequency_ghz, density_users, current_rssi]
                
                # Predict
                predicted_boost, predicted_algorithm = predict_boost_and_algorithm(boost_model, algorithm_model, scaler, label_encoder, features)
                
                # Determine explanation based on prediction and algorithm
                if predicted_boost > 20:
                    explanation = f"Excellent boost potential! The model recommends: {predicted_algorithm}."
                elif predicted_boost > 10:
                    explanation = f"Moderate improvement expected. The model recommends: {predicted_algorithm}."
                else:
                    explanation = f"Limited boost. The model recommends: {predicted_algorithm}."
                
                prediction = {
                    'predicted_boost_dbm': predicted_boost,
                    'recommended_algorithm': predicted_algorithm,
                    'explanation': explanation,
                    'input_features': {
                        'distance_km': distance_km,
                        'frequency_ghz': frequency_ghz,
                        'density_users': density_users,
                        'current_rssi': current_rssi
                    }
                }
        except ValueError as e:
            error = f'Invalid input: {str(e)}'
        except Exception as e:
            error = f'Prediction error: {str(e)}'
    
    return render_template('index.html', prediction=prediction, error=error)

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'message': '5G Network Booster AI API is running'})

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict 5G signal boost and recommended algorithm.

    Expects JSON body:
    {
        "distance_km": float,
        "frequency_ghz": float,
        "density_users": float,
        "current_rssi": float
    }

    Returns:
    {
        "predicted_boost_dbm": float,
        "recommended_algorithm": str,
        "explanation": str
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        # Validate required fields
        required_fields = ['distance_km', 'frequency_ghz', 'density_users', 'current_rssi']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

        # Extract and validate numeric values
        try:
            distance_km = float(data['distance_km'])
            frequency_ghz = float(data['frequency_ghz'])
            density_users = float(data['density_users'])
            current_rssi = float(data['current_rssi'])
        except (ValueError, KeyError):
            return jsonify({'error': 'Invalid numeric values in input'}), 400

        # Prepare features as list in correct order
        features = [distance_km, frequency_ghz, density_users, current_rssi]

        # Predict
        predicted_boost, predicted_algorithm = predict_boost_and_algorithm(boost_model, algorithm_model, scaler, label_encoder, features)

        # Simple explanation based on prediction and algorithm
        if predicted_boost > 20:
            explanation = f"Excellent boost potential! The model recommends: {predicted_algorithm}."
        elif predicted_boost > 10:
            explanation = f"Moderate improvement expected. The model recommends: {predicted_algorithm}."
        else:
            explanation = f"Limited boost. The model recommends: {predicted_algorithm}."

        return jsonify({
            'predicted_boost_dbm': predicted_boost,
            'recommended_algorithm': predicted_algorithm,
            'explanation': explanation,
            'input_features': {
                'distance_km': distance_km,
                'frequency_ghz': frequency_ghz,
                'density_users': density_users,
                'current_rssi': current_rssi
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
