"""
FC-MLP: Functional Connectivity Multi-Layer Perceptron
Binary classifier: schizophrenia vs healthy (bipolar removed - hard to obtain dataset)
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
    Input: 6670 FC features (116 ROIs upper triangular) or reduced feature set
    Output: 2 classes (schizophrenia, healthy) - binary classification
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


class FCMLPInference:
    """Inference wrapper for deployed model"""
    
    def __init__(self, 
                 model_path: str,
                 device: str = 'cpu',
                 n_classes: int = None,
                 hidden_dims: list = None,
                 input_dim: int = 6670,
                 class_names: list = None):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to saved model weights
            device: 'cuda' or 'cpu'
            n_classes: Number of classes (if checkpoint doesn't have model_config)
            hidden_dims: Hidden dimensions (if checkpoint doesn't have model_config)
            input_dim: Input dimension (default 6670)
            class_names: List of class names (e.g., ['healthy', 'parkinson'])
        """
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Check if checkpoint has model_config (production format)
        if isinstance(checkpoint, dict) and 'model_config' in checkpoint:
            # Production checkpoint format
            model_config = checkpoint['model_config']
            state_dict = checkpoint['model_state_dict']
            
            self.n_classes = model_config['n_classes']
            model_hidden_dims = model_config.get('hidden_dims', [512, 256])
            model_input_dim = model_config.get('input_dim', 6670)
            model_dropout = model_config.get('dropout', 0.5)
            
            # Load feature mask/indices if present (for feature selection)
            self.feature_mask = checkpoint.get('feature_mask', None)
            self.selected_features = checkpoint.get('selected_features', None)
            
            # Load class names from checkpoint if available
            if 'class_names' in checkpoint:
                self.class_names = checkpoint['class_names']
            elif class_names is not None:
                self.class_names = class_names
            else:
                # Fallback to default names
                if self.n_classes == 2:
                    self.class_names = ['healthy', 'disease']
                else:
                    self.class_names = [f'class_{i}' for i in range(self.n_classes)]
        else:
            # Simple state_dict format (for testing or legacy models)
            if n_classes is None:
                raise ValueError("n_classes must be provided when loading simple state_dict")
            
            state_dict = checkpoint
            self.n_classes = n_classes
            model_hidden_dims = hidden_dims or [512, 256]
            model_input_dim = input_dim
            model_dropout = 0.5
            self.feature_mask = None
            self.selected_features = None
            
            # Set class names
            if class_names is not None:
                self.class_names = class_names
            else:
                if self.n_classes == 2:
                    self.class_names = ['healthy', 'disease']
                else:
                    self.class_names = [f'class_{i}' for i in range(self.n_classes)]
        
        # Initialize model with full config
        self.model = FCMLP(
            input_dim=model_input_dim,
            hidden_dims=model_hidden_dims,
            n_classes=self.n_classes,
            dropout=model_dropout
        )
        self.model.load_state_dict(state_dict)
        self.model.to(device)
        self.model.eval()
        
        logger.info(f"Inference model loaded from {model_path} ({self.n_classes} classes: {self.class_names})")
    
    def predict(self, fc_features: np.ndarray) -> Dict:
        """
        Predict class for single or batch of FC feature vectors
        
        Args:
            fc_features: Array of shape (6670,) or (batch_size, 6670)
                        Will be reduced via feature selection if model was trained with it
        Returns:
            Dict with prediction, probabilities, class name
        """
        # Handle single sample
        if fc_features.ndim == 1:
            fc_features = fc_features[np.newaxis, :]
        
        # Apply feature selection if model was trained with it
        if self.feature_mask is not None:
            fc_features = fc_features[:, self.feature_mask]
        elif self.selected_features is not None:
            fc_features = fc_features[:, self.selected_features]
        
        # Convert to tensor
        fc_tensor = torch.FloatTensor(fc_features).to(self.device)
        
        with torch.no_grad():
            logits = self.model(fc_tensor)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
        
        # Convert to numpy
        probs_np = probs.cpu().numpy()[0]
        pred_class = int(preds.cpu().numpy()[0])
        
        # Build probability dict based on n_classes
        prob_dict = {}
        for i, class_name in enumerate(self.class_names):
            prob_dict[class_name] = float(probs_np[i])
        
        result = {
            'predicted_class': pred_class,
            'predicted_label': self.class_names[pred_class],
            'probabilities': prob_dict,
            'confidence': float(probs_np[pred_class])
        }
        
        return result
