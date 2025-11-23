import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.dataset import TimeSeriesDataset, load_sunspot_data
from src.data.preprocessing import TimeSeriesPreprocessor

def test_sunspot_data_loading():
    """Test sunspot data loading."""
    data = load_sunspot_data()
    
    assert len(data) > 0
    assert isinstance(data, np.ndarray)
    assert data.dtype == np.float32

def test_dataset_creation():
    """Test time series dataset creation."""
    # Create synthetic data
    data = np.sin(np.linspace(0, 4*np.pi, 1000))
    
    dataset = TimeSeriesDataset(
        data=data,
        sequence_length=50,
        prediction_horizon=10,
        train=True
    )
    
    assert len(dataset) > 0
    
    # Test getting an item
    x, y = dataset[0]
    assert x.shape == (50, 1)
    assert y.shape == (50, 1)

def test_preprocessor():
    """Test time series preprocessor."""
    preprocessor = TimeSeriesPreprocessor()
    
    # Create test data
    data = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    
    # Fit and transform
    transformed = preprocessor.fit_transform(data)
    
    assert len(transformed) == len(data)
    assert np.isclose(np.mean(transformed), 0, atol=1e-7)
    assert np.isclose(np.std(transformed), 1, atol=1e-7)
    
    # Test inverse transform
    original = preprocessor.inverse_transform(transformed)
    assert np.allclose(original, data, atol=1e-6)

if __name__ == "__main__":
    pytest.main([__file__])