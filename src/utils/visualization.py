import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional
import seaborn as sns

def plot_training_history(history: Dict[str, List[float]]):
    """Plot training and validation loss history."""
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_losses'], label='Training Loss')
    plt.plot(history['val_losses'], label='Validation Loss')
    plt.title('Training History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_results(predictions: np.ndarray, targets: np.ndarray, test_data: np.ndarray):
    """Plot forecasting results."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Overall test data with predictions
    axes[0, 0].plot(test_data, label='True Data', alpha=0.7)
    axes[0, 0].set_title('Test Data Overview')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot 2: Sample predictions vs targets
    sample_idx = min(5, len(predictions) - 1)
    axes[0, 1].plot(targets[sample_idx], label='True', marker='o')
    axes[0, 1].plot(predictions[sample_idx], label='Predicted', marker='s')
    axes[0, 1].set_title('Sample Forecast')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot 3: Prediction scatter plot
    flat_preds = predictions.flatten()
    flat_targets = targets.flatten()
    axes[1, 0].scatter(flat_targets, flat_preds, alpha=0.6)
    axes[1, 0].plot([flat_targets.min(), flat_targets.max()], 
                    [flat_targets.min(), flat_targets.max()], 'r--', lw=2)
    axes[1, 0].set_xlabel('True Values')
    axes[1, 0].set_ylabel('Predicted Values')
    axes[1, 0].set_title('Prediction vs True Values')
    axes[1, 0].grid(True)
    
    # Plot 4: Error distribution
    errors = flat_preds - flat_targets
    axes[1, 1].hist(errors, bins=30, alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(x=0, color='r', linestyle='--')
    axes[1, 1].set_xlabel('Prediction Error')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Distribution')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('forecasting_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_state_analysis(states: np.ndarray, state_names: Optional[List[str]] = None):
    """Plot analysis of latent states."""
    n_states = states.shape[-1]
    if state_names is None:
        state_names = [f'State {i+1}' for i in range(n_states)]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot state trajectories
    for i in range(min(5, n_states)):
        axes[0, 0].plot(states[:, i], label=state_names[i], alpha=0.7)
    axes[0, 0].set_title('Latent State Trajectories')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot state correlations
    state_corr = np.corrcoef(states.T)
    im = axes[0, 1].imshow(state_corr, cmap='coolwarm', vmin=-1, vmax=1)
    axes[0, 1].set_title('State Correlation Matrix')
    plt.colorbar(im, ax=axes[0, 1])
    
    # Plot state variances
    state_vars = np.var(states, axis=0)
    axes[1, 0].bar(range(n_states), state_vars)
    axes[1, 0].set_title('State Variances')
    axes[1, 0].set_xlabel('State Index')
    axes[1, 0].set_ylabel('Variance')
    axes[1, 0].grid(True)
    
    # Plot state distribution
    axes[1, 1].boxplot(states)
    axes[1, 1].set_title('State Distributions')
    axes[1, 1].set_xlabel('State Index')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('state_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()