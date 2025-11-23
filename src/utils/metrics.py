import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error

def calculate_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """
    Calculate forecasting performance metrics.
    
    Args:
        predictions: Model predictions
        targets: Ground truth targets
    
    Returns:
        Dictionary of metric names and values
    """
    # Flatten arrays for metric calculation
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    # Remove any NaN values
    mask = ~(np.isnan(pred_flat) | np.isnan(target_flat))
    pred_flat = pred_flat[mask]
    target_flat = target_flat[mask]
    
    metrics = {}
    
    # Mean Squared Error
    metrics['MSE'] = mean_squared_error(target_flat, pred_flat)
    
    # Root Mean Squared Error
    metrics['RMSE'] = np.sqrt(metrics['MSE'])
    
    # Mean Absolute Error
    metrics['MAE'] = mean_absolute_error(target_flat, pred_flat)
    
    # Mean Absolute Percentage Error
    epsilon = 1e-8  # to avoid division by zero
    metrics['MAPE'] = np.mean(np.abs((target_flat - pred_flat) / (target_flat + epsilon))) * 100
    
    # R-squared
    ss_res = np.sum((target_flat - pred_flat) ** 2)
    ss_tot = np.sum((target_flat - np.mean(target_flat)) ** 2)
    metrics['R2'] = 1 - (ss_res / (ss_tot + epsilon))
    
    # Explained Variance Score
    metrics['Explained_Variance'] = 1 - (np.var(target_flat - pred_flat) / np.var(target_flat))
    
    return metrics

def calculate_horizon_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[int, Dict[str, float]]:
    """
    Calculate metrics for each prediction horizon.
    
    Args:
        predictions: Array of shape (n_samples, horizon)
        targets: Array of shape (n_samples, horizon)
    
    Returns:
        Dictionary with horizon as key and metrics as value
    """
    horizon_metrics = {}
    horizon = predictions.shape[1]
    
    for h in range(horizon):
        horizon_predictions = predictions[:, h]
        horizon_targets = targets[:, h]
        
        # Remove NaN values
        mask = ~(np.isnan(horizon_predictions) | np.isnan(horizon_targets))
        horizon_predictions = horizon_predictions[mask]
        horizon_targets = horizon_targets[mask]
        
        if len(horizon_predictions) > 0:
            horizon_metrics[h] = calculate_metrics(
                horizon_predictions.reshape(-1, 1), 
                horizon_targets.reshape(-1, 1)
            )
    
    return horizon_metrics