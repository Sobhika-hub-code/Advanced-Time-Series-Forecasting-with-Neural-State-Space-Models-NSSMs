import numpy as np
import pandas as pd
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler

class TimeSeriesPreprocessor:
    """
    Preprocessor for time series data.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform the data."""
        data_2d = data.reshape(-1, 1)
        transformed = self.scaler.fit_transform(data_2d)
        self.fitted = True
        return transformed.flatten()
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted scaler."""
        if not self.fitted:
            raise ValueError("Scaler not fitted. Call fit_transform first.")
        data_2d = data.reshape(-1, 1)
        transformed = self.scaler.transform(data_2d)
        return transformed.flatten()
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform data."""
        if not self.fitted:
            raise ValueError("Scaler not fitted. Call fit_transform first.")
        data_2d = data.reshape(-1, 1)
        original = self.scaler.inverse_transform(data_2d)
        return original.flatten()

def create_sequences(
    data: np.ndarray,
    sequence_length: int,
    prediction_horizon: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for time series forecasting.
    
    Args:
        data: Time series data
        sequence_length: Length of input sequences
        prediction_horizon: Length of prediction sequences
    
    Returns:
        Tuple of (input_sequences, target_sequences)
    """
    sequences = []
    targets = []
    
    for i in range(len(data) - sequence_length - prediction_horizon + 1):
        sequences.append(data[i:i + sequence_length])
        targets.append(data[i + sequence_length:i + sequence_length + prediction_horizon])
    
    return np.array(sequences), np.array(targets)