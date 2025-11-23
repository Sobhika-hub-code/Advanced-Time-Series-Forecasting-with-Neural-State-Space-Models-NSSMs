import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

class NSSMTrainer:
    """
    Trainer for Neural State Space Models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        optimizer: optim.Optimizer,
        device: torch.device,
        patience: int = 10
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.patience = patience
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        
    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """Train the model."""
        self.model.to(self.device)
        
        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_idx, (data, target) in enumerate(tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(data)
                predictions = outputs['predictions']
                
                # Compute loss (MSE between predictions and next observations)
                loss = nn.MSELoss()(predictions, target)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(self.train_loader)
            self.train_losses.append(avg_train_loss)
            
            # Validation phase
            avg_val_loss = self.validate()
            self.val_losses.append(avg_val_loss)
            
            print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")
            
            # Early stopping check
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self.epochs_no_improve = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                self.epochs_no_improve += 1
                
            if self.epochs_no_improve >= self.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        self.model.load_state_dict(torch.load('best_model.pth'))
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def validate(self) -> float:
        """Validate the model."""
        self.model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                outputs = self.model(data)
                predictions = outputs['predictions']
                
                loss = nn.MSELoss()(predictions, target)
                val_loss += loss.item()
        
        return val_loss / len(self.val_loader)
    
    def forecast(
        self, 
        test_loader: torch.utils.data.DataLoader,
        horizon: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate forecasts on test data."""
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Get multi-step forecasts
                outputs = self.model(data, prediction_horizon=horizon)
                forecasts = outputs['forecasts']
                
                all_predictions.append(forecasts.cpu().numpy())
                all_targets.append(target.cpu().numpy())
        
        return np.concatenate(all_predictions), np.concatenate(all_targets)