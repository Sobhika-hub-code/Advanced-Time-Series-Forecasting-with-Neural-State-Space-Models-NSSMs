import torch
import torch.nn as nn
from typing import Tuple, Optional, Dict
import numpy as np

class ExtendedKalmanFilter:
    """
    Extended Kalman Filter for non-linear state space models.
    """
    
    def __init__(self, state_dim: int, observation_dim: int):
        self.state_dim = state_dim
        self.observation_dim = observation_dim
    
    def filter(
        self,
        observations: torch.Tensor,
        transition_fn: callable,
        emission_fn: callable,
        process_noise: torch.Tensor,
        observation_noise: torch.Tensor,
        initial_state: torch.Tensor,
        initial_covariance: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Run Extended Kalman Filter.
        
        Args:
            observations: Sequence of observations
            transition_fn: State transition function
            emission_fn: Observation emission function
            process_noise: Process noise covariance
            observation_noise: Observation noise covariance
            initial_state: Initial state estimate
            initial_covariance: Initial state covariance
        
        Returns:
            Dictionary containing filtering results
        """
        batch_size, seq_len, _ = observations.shape
        
        # Initialize storage
        filtered_means = torch.zeros(batch_size, seq_len, self.state_dim)
        filtered_covs = torch.zeros(batch_size, seq_len, self.state_dim, self.state_dim)
        predicted_observations = torch.zeros(batch_size, seq_len, self.observation_dim)
        
        state_mean = initial_state
        state_cov = initial_covariance
        
        for t in range(seq_len):
            # Prediction step
            state_mean_pred = transition_fn(state_mean)
            
            # Compute transition Jacobian
            F = self._compute_jacobian(transition_fn, state_mean)
            state_cov_pred = F @ state_cov @ F.transpose(1, 2) + process_noise
            
            # Update step
            observation_pred = emission_fn(state_mean_pred)
            
            # Compute emission Jacobian
            H = self._compute_jacobian(emission_fn, state_mean_pred)
            
            # Innovation covariance
            S = H @ state_cov_pred @ H.transpose(1, 2) + observation_noise
            
            # Kalman gain
            K = state_cov_pred @ H.transpose(1, 2) @ torch.inverse(S)
            
            # Update state estimate
            innovation = observations[:, t] - observation_pred
            state_mean = state_mean_pred + (K @ innovation.unsqueeze(-1)).squeeze(-1)
            
            # Update covariance
            I = torch.eye(self.state_dim).unsqueeze(0).repeat(batch_size, 1, 1)
            state_cov = (I - K @ H) @ state_cov_pred
            
            # Store results
            filtered_means[:, t] = state_mean
            filtered_covs[:, t] = state_cov
            predicted_observations[:, t] = observation_pred
        
        return {
            'filtered_states': filtered_means,
            'filtered_covariances': filtered_covs,
            'predicted_observations': predicted_observations
        }
    
    def _compute_jacobian(self, fn: callable, x: torch.Tensor) -> torch.Tensor:
        """Compute Jacobian of function fn at point x."""
        batch_size, state_dim = x.shape
        output_dim = fn(x).shape[1] if len(fn(x).shape) > 1 else 1
        
        J = torch.zeros(batch_size, output_dim, state_dim)
        x.requires_grad_(True)
        
        y = fn(x)
        
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        
        for i in range(output_dim):
            if output_dim == 1:
                grad_output = torch.ones_like(y)
            else:
                grad_output = torch.zeros_like(y)
                grad_output[:, i] = 1.0
            
            gradient = torch.autograd.grad(
                y, x, grad_outputs=grad_output,
                retain_graph=True, create_graph=True
            )[0]
            J[:, i, :] = gradient
        
        return J