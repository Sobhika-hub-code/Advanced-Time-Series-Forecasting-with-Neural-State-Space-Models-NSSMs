import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import yaml
import os

from src.data.dataset import TimeSeriesDataset, load_sunspot_data, create_synthetic_chaotic_data
from src.models.nssm import NeuralStateSpaceModel
from src.models.baseline_models import LSTMModel
from src.training.trainer import NSSMTrainer
from src.utils.metrics import calculate_metrics
from src.utils.visualization import plot_results, plot_training_history

def main():
    # Configuration
    config = {
        'data': {
            'dataset': 'sunspots',
            'sequence_length': 100,
            'prediction_horizon': 20,
            'batch_size': 32,
            'train_ratio': 0.7,
            'val_ratio': 0.15
        },
        'model': {
            'state_dim': 20,
            'observation_dim': 1,
            'hidden_dim': 128,
            'num_layers': 3,
            'dropout': 0.2
        },
        'training': {
            'num_epochs': 200,
            'learning_rate': 0.001,
            'patience': 20
        }
    }
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    if config['data']['dataset'] == 'sunspots':
        data = load_sunspot_data()
    else:
        data = create_synthetic_chaotic_data()
    
    # Create datasets
    n_total = len(data)
    n_train = int(n_total * config['data']['train_ratio'])
    n_val = int(n_total * config['data']['val_ratio'])
    
    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:]
    
    train_dataset = TimeSeriesDataset(
        train_data,
        sequence_length=config['data']['sequence_length'],
        prediction_horizon=1,
        train=True
    )
    
    val_dataset = TimeSeriesDataset(
        val_data, 
        sequence_length=config['data']['sequence_length'],
        prediction_horizon=1,
        train=True
    )
    
    test_dataset = TimeSeriesDataset(
        test_data,
        sequence_length=config['data']['sequence_length'],
        prediction_horizon=config['data']['prediction_horizon'],
        train=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=config['data']['batch_size'])
    test_loader = DataLoader(test_dataset, batch_size=1)
    
    # Initialize model
    model = NeuralStateSpaceModel(
        state_dim=config['model']['state_dim'],
        observation_dim=config['model']['observation_dim'],
        hidden_dim=config['model']['hidden_dim'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout']
    )
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    # Trainer
    trainer = NSSMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        patience=config['training']['patience']
    )
    
    # Train model
    print("Starting training...")
    history = trainer.train(config['training']['num_epochs'])
    
    # Generate forecasts
    print("Generating forecasts...")
    predictions, targets = trainer.forecast(test_loader, config['data']['prediction_horizon'])
    
    # Calculate metrics
    metrics = calculate_metrics(predictions, targets)
    print("\nModel Performance Metrics:")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")
    
    # Plot results
    plot_training_history(history)
    plot_results(predictions, targets, test_data)
    
    # Save results
    os.makedirs('experiments/results', exist_ok=True)
    np.save('experiments/results/predictions.npy', predictions)
    np.save('experiments/results/targets.npy', targets)
    
    print("Project completed successfully!")

if __name__ == "__main__":
    main()