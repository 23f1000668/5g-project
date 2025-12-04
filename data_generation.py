import numpy as np
import pandas as pd

def generate_synthetic_5g_data(n_samples=1000):
    """
    Generate synthetic dataset for 5G network booster AI model.
    
    Features:
    - distance_km: Distance to nearest tower (0.1 to 10 km)
    - frequency_ghz: Frequency band (2.5, 3.5, 28 GHz)
    - density_users: User density per sq km (10 to 200)
    - current_rssi: Current RSSI in dBm (-100 to -50)
    
    Target:
    - boost_dbm: Predicted signal boost improvement (0 to 30 dBm)
      Simulated as: boost = 20 - (distance * 2) + (if freq==28: -5 else 0) - (density/100) + (100 + current_rssi)/5 + noise
    """
    np.random.seed(42)  # For reproducibility
    
    # Generate features
    distance_km = np.random.uniform(0.1, 10, n_samples)
    frequency_ghz = np.random.choice([2.5, 3.5, 28], n_samples, p=[0.4, 0.4, 0.2])
    density_users = np.random.uniform(10, 200, n_samples)
    current_rssi = np.random.uniform(-100, -50, n_samples)
    
    # Simulate target: Realistic 5G boost prediction
    freq_factor = np.where(frequency_ghz == 28, -5, 0)  # mmWave has higher attenuation
    density_factor = -density_users / 100  # Higher density reduces per-user boost
    rssi_factor = (100 + current_rssi) / 5  # Weaker signal allows more boost potential
    distance_factor = -distance_km * 2  # Distance attenuates signal
    base_boost = 20  # Base booster capability
    
    boost_dbm = base_boost + distance_factor + freq_factor + density_factor + rssi_factor
    boost_dbm = np.clip(boost_dbm + np.random.normal(0, 2, n_samples), 0, 30)  # Add noise, clip to realistic range

    # Determine algorithm based on boost ranges
    algorithm = np.where(boost_dbm > 20, 'deploy_booster',
                         np.where(boost_dbm > 10, 'adjust_antenna', 'no_action'))

    # Create DataFrame
    data = pd.DataFrame({
        'distance_km': distance_km,
        'frequency_ghz': frequency_ghz,
        'density_users': density_users,
        'current_rssi': current_rssi,
        'boost_dbm': boost_dbm,
        'algorithm': algorithm
    })
    
    return data

if __name__ == "__main__":
    data = generate_synthetic_5g_data()
    data.to_csv('5g_data.csv', index=False)
    print(f"Generated {len(data)} samples and saved to 5g_data.csv")
    print(data.head())
