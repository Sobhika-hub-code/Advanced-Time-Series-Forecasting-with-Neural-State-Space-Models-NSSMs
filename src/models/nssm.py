import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import numpy as np

class NeuralStateSpaceModel(nn.Module):
    """
    Neural State Space Model for time series forecasting.
    
    Args:
        state_dim: Dimension of latent state
        observation_dim: Dimension of observations
        hidden_dim: Hidden dimension for neural networks
        num_layers: Number of layers in MLPs
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        state_dim: int = 10,
        observation_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.observation_dim = observation_dim
        self.hidden_dim = hidden_dim
        
        # State transition network
        self.transition_net = self._build_mlp(
            state_dim, state_dim, hidden_dim, num_layers, dropout
        )
        
        # Emission network
        self.emission_net = self._build_mlp(
            state_dim, observation_dim, hidden_dim, num_layers, dropout
        )
        
        # Learnable parameters for noise covariances
        self.process_noise = nn.Parameter(torch.eye(state_dim) * 0.1)
        self.observation_noise = nn.Parameter(torch.eye(observation_dim) * 0.1)
        
        # Initial state distribution parameters
        self.initial_state_mean = nn.Parameter(torch.zeros(state_dim))
        self.initial_state_cov = nn.Parameter(torch.eye(state_dim))
    
    def _build_mlp(
        self, 
        input_dim: int, 
        output_dim: int, 
        hidden_dim: int, 
        num_layers: int, 
        dropout: float
    ) -> nn.Module:
        """Build a multi-layer perceptron."""
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)
    
    def transition_function(self, state: torch.Tensor) -> torch.Tensor:
        """State transition function: x_t = f(x_{t-1}) + w_t"""
        return self.transition_net(state)
    
    def emission_function(self, state: torch.Tensor) -> torch.Tensor:
        """Emission function: y_t = h(x_t) + v_t"""
        return self.emission_net(state)
    
    def forward(
        self, 
        observations: torch.Tensor,
        prediction_horizon: int = 0
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            observations: Tensor of shape (batch_size, seq_len, observation_dim)
            prediction_horizon: Number of steps to forecast beyond input sequence
            
        Returns:
            Dictionary containing:
                - filtered_states: Filtered state estimates
                - smoothed_states: Smoothed state estimates  
                - predictions: One-step ahead predictions
                - forecasts: Multi-step forecasts if prediction_horizon > 0
        """
        batch_size, seq_len, _ = observations.shape
        
        # Initialize Kalman filter
        state_mean = self.initial_state_mean.unsqueeze(0).repeat(batch_size, 1)
        state_cov = self.initial_state_cov.unsqueeze(0).repeat(batch_size, 1, 1)
        
        # Storage for results
        filtered_means = torch.zeros(batch_size, seq_len, self.state_dim)
        filtered_covs = torch.zeros(batch_size, seq_len, self.state_dim, self.state_dim)
        predictions = torch.zeros(batch_size, seq_len, self.observation_dim)
        
        # Kalman filter forward pass
        for t in range(seq_len):
            # Prediction step
            state_mean_pred = self.transition_function(state_mean)
            # Simplified covariance prediction
            state_cov_pred = state_cov + self.process_noise.unsqueeze(0)
            
            # Update step
            observation_pred = self.emission_function(state_mean_pred)
            innovation = observations[:, t] - observation_pred
            
            # Kalman gain (simplified)
            H = self._compute_emission_jacobian(state_mean_pred)
            S = H @ state_cov_pred @ H.transpose(1, 2) + self.observation_noise.unsqueeze(0)
            K = state_cov_pred @ H.transpose(1, 2) @ torch.inverse(S)
            
            state_mean = state_mean_pred + (K @ innovation.unsqueeze(-1)).squeeze(-1)
            state_cov = (torch.eye(self.state_dim).unsqueeze(0) - K @ H) @ state_cov_pred
            
            # Store results
            filtered_means[:, t] = state_mean
            filtered_covs[:, t] = state_cov
            predictions[:, t] = observation_pred
        
        # Generate forecasts if requested
        forecasts = None
        if prediction_horizon > 0:
            forecasts = self._generate_forecasts(
                state_mean, state_cov, prediction_horizon
            )
        
        return {
            'filtered_states': filtered_means,
            'filtered_covariances': filtered_covs,
            'predictions': predictions,
            'forecasts': forecasts
        }
    
    def _compute_emission_jacobian(self, state: torch.Tensor) -> torch.Tensor:
        """Compute Jacobian of emission function using automatic differentiation."""
        batch_size = state.shape[0]
        H = torch.zeros(batch_size, self.observation_dim, self.state_dim)
        
        for i in range(self.observation_dim):
            def emission_i(s):
                return self.emission_function(s)[:, i]
            
            jac = torch.autograd.functional.jacobian(
                emission_i, state, create_graph=True
            )
            # Handle batch dimension
            if batch_size == 1:
                H[:, i, :] = jac.squeeze(0)
            else:
                H[:, i, :] = torch.diagonal(jac, dim1=0, dim2=1).T
        
        return H
    
    def _generate_forecasts(
        self,
        initial_state: torch.Tensor,
        initial_cov: torch.Tensor,
        horizon: int
    ) -> torch.Tensor:
        """Generate multi-step forecasts."""
        batch_size = initial_state.shape[0]
        forecasts = torch.zeros(batch_size, horizon, self.observation_dim)
        
        current_state = initial_state
        current_cov = initial_cov
        
        for t in range(horizon):
            # State prediction
            current_state = self.transition_function(current_state)
            current_cov = current_cov + self.process_noise.unsqueeze(0)
            
            # Observation prediction
            forecast = self.emission_function(current_state)
            forecasts[:, t] = forecast
        
        return forecasts