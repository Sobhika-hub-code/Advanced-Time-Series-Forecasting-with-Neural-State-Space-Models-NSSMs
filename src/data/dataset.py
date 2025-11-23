import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Tuple, Optional
import statsmodels.api as sm

class TimeSeriesDataset(Dataset):
    """
    Dataset for time series forecasting tasks.
    """
    
    def __init__(
        self,
        data: np.ndarray,
        sequence_length: int = 50,
        prediction_horizon: int = 10,
        train: bool = True,
        train_ratio: float = 0.8,
        normalize: bool = True
    ):
        self.data = data
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.train = train
        self.normalize = normalize
        
        # Normalize data
        if normalize:
            self.data_mean = np.mean(data[:int(len(data) * train_ratio)])
            self.data_std = np.std(data[:int(len(data) * train_ratio)])
            self.data = (data - self.data_mean) / self.data_std
        
        # Split data
        split_idx = int(len(data) * train_ratio)
        if train:
            self.data = self.data[:split_idx]
        else:
            self.data = self.data[split_idx:]
    
    def __len__(self) -> int:
        return len(self.data) - self.sequence_length - self.prediction_horizon + 1
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input sequence
        x = self.data[idx:idx + self.sequence_length]
        
        # Target (next sequence for training, future horizon for validation)
        if self.train:
            y = self.data[idx + 1:idx + self.sequence_length + 1]
        else:
            y = self.data[idx + self.sequence_length:idx + self.sequence_length + self.prediction_horizon]
        
        return torch.FloatTensor(x).unsqueeze(-1), torch.FloatTensor(y).unsqueeze(-1)

def load_sunspot_data() -> np.ndarray:
    """Load and preprocess sunspot data."""
    data = sm.datasets.sunspots.load_pandas().data['SUNACTIVITY'].values
    return data.astype(np.float32)

def create_synthetic_chaotic_data(
    n_samples: int = 2000,
    seed: int = 42
) -> np.ndarray:
    """Create synthetic chaotic time series data."""
    np.random.seed(seed)
    
    # Lorenz system parameters
    sigma, rho, beta = 10.0, 28.0, 8.0/3.0
    dt = 0.01
    
    # Initialize
    x = np.zeros(n_samples)
    y = np.zeros(n_samples) 
    z = np.zeros(n_samples)
    
    x[0], y[0], z[0] = 1.0, 1.0, 1.0
    
    # Generate Lorenz system
    for i in range(n_samples - 1):
        dx = sigma * (y[i] - x[i])
        dy = x[i] * (rho - z[i]) - y[i]
        dz = x[i] * y[i] - beta * z[i]
        
        x[i+1] = x[i] + dx * dt
        y[i+1] = y[i] + dy * dt  
        z[i+1] = z[i] + dz * dt
    
    # Combine and add seasonality/trend
    t = np.arange(n_samples)
    seasonal = 5 * np.sin(2 * np.pi * t / 365)
    trend = 0.001 * t
    
    combined = x + seasonal + trend
    return combined.astype(np.float32)