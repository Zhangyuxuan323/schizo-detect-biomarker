"""
FC-MLP: Functional Connectivity Multi-Layer Perceptron
3-class classifier: schizophrenia, bipolar disorder, healthy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FCMLP(nn.Module):
    """
    MLP for functional connectivity-based classification
    Input: 6670 FC features (116 ROIs upper triangular)
    Output: 3 classes (schizophrenia, bipolar, healthy)
    """
    
    def __init__(self, 
                 input_dim: int = 6670,
                 hidden_dims: list = [512, 256],
                 n_classes: int = 3,
                 dropout: float = 0.5):
        """
        Initialize FC-MLP
        
        Args:
            input_dim: Number of FC features (default 6670 for 116 ROIs)
            hidden_dims: Hidden layer dimensions
            n_classes: Number of output classes
            dropout: Dropout probability
        """
        super(FCMLP, self).__init__()
        
        self.input_dim = input_dim
        self.n_classes = n_classes
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, n_classes))
        
        self.network = nn.Sequential(*layers)
        
        logger.info(f"FC-MLP initialized: {input_dim} -> {hidden_dims} -> {n_classes}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, 6670)
        Returns:
            Logits (batch_size, 3)
        """
        return self.network(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities (softmax)"""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels"""
        probs = self.predict_proba(x)
        return torch.argmax(probs, dim=1)


class FCMLPTrainer:
    """Training wrapper for FC-MLP"""
    
    def __init__(self, 
                 model: FCMLP,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-4):
        """
        Initialize trainer
        
        Args:
            model: FC-MLP model instance
            device: 'cuda' or 'cpu'
            learning_rate: Adam learning rate
            weight_decay: L2 regularization
        """
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Trainer initialized on device: {device}")
    
    def train_epoch(self, 
                   train_loader: torch.utils.data.DataLoader) -> float:
        """
        Train for one epoch
        
        Args:
            train_loader: DataLoader with (fc_features, labels)
        Returns:
            Average loss
        """
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (fc_features, labels) in enumerate(train_loader):
            fc_features = fc_features.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(fc_features)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def evaluate(self, 
                val_loader: torch.utils.data.DataLoader) -> Dict:
        """
        Evaluate on validation set
        
        Args:
            val_loader: DataLoader with (fc_features, labels)
        Returns:
            Dict with metrics (loss, accuracy, per-class accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for fc_features, labels in val_loader:
                fc_features = fc_features.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(fc_features)
                loss = self.criterion(logits, labels)
                
                preds = torch.argmax(logits, dim=1)
                
                total_loss += loss.item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Compute metrics
        accuracy = np.mean(all_preds == all_labels)
        
        # Per-class accuracy
        class_acc = {}
        class_names = ['schizophrenia', 'bipolar', 'healthy']
        for i, class_name in enumerate(class_names):
            mask = all_labels == i
            if mask.sum() > 0:
                class_acc[class_name] = np.mean(all_preds[mask] == all_labels[mask])
            else:
                class_acc[class_name] = 0.0
        
        metrics = {
            'loss': total_loss / len(val_loader),
            'accuracy': accuracy,
            'class_accuracy': class_acc
        }
        
        return metrics
    
    def save_model(self, save_path: str):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_config': {
                'input_dim': self.model.input_dim,
                'n_classes': self.model.n_classes
            }
        }, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path: str):
        """Load model weights"""
        checkpoint = torch.load(load_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"Model loaded from {load_path}")


class FCMLPInference:
    """Inference wrapper for deployed model"""
    
    def __init__(self, 
                 model_path: str,
                 device: str = 'cpu'):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to saved model weights
            device: 'cuda' or 'cpu'
        """
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        model_config = checkpoint['model_config']
        
        # Initialize model with full config
        self.model = FCMLP(
            input_dim=model_config['input_dim'],
            hidden_dims=model_config.get('hidden_dims', [512, 256]),
            n_classes=model_config['n_classes'],
            dropout=model_config.get('dropout', 0.5)
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        self.class_names = ['schizophrenia', 'bipolar', 'healthy']
        
        logger.info(f"Inference model loaded from {model_path}")
    
    def predict(self, fc_features: np.ndarray) -> Dict:
        """
        Predict class for single or batch of FC feature vectors
        
        Args:
            fc_features: Array of shape (6670,) or (batch_size, 6670)
        Returns:
            Dict with prediction, probabilities, class name
        """
        # Handle single sample
        if fc_features.ndim == 1:
            fc_features = fc_features[np.newaxis, :]
        
        # Convert to tensor
        fc_tensor = torch.FloatTensor(fc_features).to(self.device)
        
        with torch.no_grad():
            logits = self.model(fc_tensor)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
        
        # Convert to numpy
        probs_np = probs.cpu().numpy()[0]
        pred_class = int(preds.cpu().numpy()[0])
        
        result = {
            'predicted_class': pred_class,
            'predicted_label': self.class_names[pred_class],
            'probabilities': {
                'schizophrenia': float(probs_np[0]),
                'bipolar': float(probs_np[1]),
                'healthy': float(probs_np[2])
            },
            'confidence': float(probs_np[pred_class])
        }
        
        return result


if __name__ == "__main__":
    # Test model
    model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=3)
    
    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 6670)
    output = model(dummy_input)
    
    print(f"Model output shape: {output.shape}")
    print(f"Sample logits: {output[0]}")
    
    # Test prediction
    probs = model.predict_proba(dummy_input)
    print(f"Sample probabilities: {probs[0]}")
    
    # Test inference
    trainer = FCMLPTrainer(model)
    save_path = "models/saved_models/fc_mlp_test.pt"
    trainer.save_model(save_path)
    
    # Load for inference
    # inference = FCMLPInference(save_path)
    # result = inference.predict(dummy_input[0].numpy())
    # print(f"Inference result: {result}")
