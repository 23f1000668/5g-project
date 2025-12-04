import requests
import json

def test_5g_predict():
    """
    Test the /predict endpoint of the 5G Network Booster API.
    
    Note: Ensure the Flask server is running (python run.py) before executing this script.
    """
    url = 'http://localhost:5000/predict'
    
    # Sample input data
    sample_data = {
        "distance_km": 1.0,
        "frequency_ghz": 3.5,
        "density_users": 50,
        "current_rssi": -80
    }
    
    headers = {'Content-Type': 'application/json'}
    
    try:
        response = requests.post(url, data=json.dumps(sample_data), headers=headers)
        response.raise_for_status()  # Raise an error for bad status codes
        
        result = response.json()
        print("Prediction Test Successful!")
        print(f"Input: {sample_data}")
        print(f"Output: {result}")
        
        # Test health endpoint
        health_response = requests.get('http://localhost:5000/health')
        print(f"\nHealth Check: {health_response.json()}")
        
    except requests.exceptions.RequestException as e:
        print(f"Error testing API: {e}")
        print("Make sure the Flask server is running on localhost:5000")

if __name__ == "__main__":
    test_5g_predict()
