import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

def create_dataset(n_samples=500, random_state=42):
    np.random.seed(random_state)

    temperature = np.random.normal(22.5, 0.8, n_samples)
    pressure = np.random.normal(10.7, 0.3, n_samples)
    vibration = np.random.normal(3.1, 0.15, n_samples)

    data = {
        "Temperature": temperature,
        "Pressure": pressure,
        "Vibration": vibration
    }

    df = pd.DataFrame(data)

    return df

def scale_data(df):
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler