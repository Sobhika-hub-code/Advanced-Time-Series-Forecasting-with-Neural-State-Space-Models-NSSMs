import torch
import pytest
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.nssm import NeuralStateSpaceModel
from src.models.baseline_models import LSTMModel

def test_nssm_initialization():
    """Test Neural State Space Model initialization."""
    model = NeuralStateSpaceModel(
        state_dim=10,
        observation_dim=1,
        hidden_dim=64,
        num_layers=2
    )
    
    assert model.state_dim == 10
    assert model.observation_dim == 1
    assert model.transition_net is not None
    assert model.emission_net is not None

def test_nssm_forward_pass():
    """Test NSSM forward pass."""
    model = NeuralStateSpaceModel(state_dim=5, observation_dim=1)
    
    # Create dummy data
    batch_size, seq_len = 4, 10
    x = torch.randn(batch_size, seq_len, 1)
    
    # Forward pass
    outputs = model(x)
    
    assert 'predictions' in outputs
    assert 'filtered_states' in outputs
    assert outputs['predictions'].shape == (batch_size, seq_len, 1)
    assert outputs['filtered_states'].shape == (batch_size, seq_len, 5)

def test_lstm_initialization():
    """Test LSTM model initialization."""
    model = LSTMModel(
        input_dim=1,
        hidden_dim=64,
        output_dim=1
    )
    
    assert model.hidden_dim == 64
    assert model.lstm is not None

def test_lstm_forward_pass():
    """Test LSTM forward pass."""
    model = LSTMModel(input_dim=1, hidden_dim=32, output_dim=1)
    
    # Create dummy data
    batch_size, seq_len = 4, 10
    x = torch.randn(batch_size, seq_len, 1)
    
    # Forward pass
    output = model(x)
    
    assert output.shape == (batch_size, seq_len, 1)

if __name__ == "__main__":
    pytest.main([__file__])