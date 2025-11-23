import optuna
import torch
import torch.nn as nn
from typing import Dict, Any
import numpy as np

from src.models.nssm import NeuralStateSpaceModel
from src.training.trainer import NSSMTrainer

def objective(trial: optuna.Trial, train_loader, val_loader, device) -> float:
    """Objective function for hyperparameter optimization."""
    
    # Suggest hyperparameters
    state_dim = trial.suggest_categorical('state_dim', [10, 20, 30, 50])
    hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
    num_layers = trial.suggest_int('num_layers', 2, 4)
    dropout = trial.suggest_float('dropout', 0.1, 0.3)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    
    # Create model
    model = NeuralStateSpaceModel(
        state_dim=state_dim,
        observation_dim=1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout
    )
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Trainer
    trainer = NSSMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        patience=10
    )
    
    # Train and return validation loss
    history = trainer.train(50)  # Short training for tuning
    return min(history['val_losses'])

def run_hyperparameter_optimization(train_loader, val_loader, device, n_trials: int = 20):
    """Run hyperparameter optimization using Optuna."""
    
    study = optuna.create_study(direction='minimize')
    study.optimize(
        lambda trial: objective(trial, train_loader, val_loader, device),
        n_trials=n_trials
    )
    
    print("Best trial:")
    trial = study.best_trial
    print(f"  Value: {trial.value:.4f}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
    
    return study.best_params