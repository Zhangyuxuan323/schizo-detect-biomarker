"""
Training Script for FC-MLP Model
Placeholder for when clinical data becomes available
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import yaml
from tqdm import tqdm

from data.preprocessing import AALPreprocessor
from models.fc_mlp import FCMLP, FCMLPTrainer
from models.model_registry import ModelRegistry, create_preprocessing_config


def load_config(config_path: str = "../configs/model_config.yaml"):
    """Load training configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def preprocess_dataset(data_paths: list, labels: list):
    """
    Preprocess all fMRI data
    
    Args:
        data_paths: List of paths to BOLD NIfTI files
        labels: List of labels (0=schizophrenia, 1=bipolar, 2=healthy)
    
    Returns:
        fc_features: Array of shape (n_subjects, 6670)
        labels: Array of labels
    """
    preprocessor = AALPreprocessor()
    fc_features_list = []
    
    print("Preprocessing fMRI data...")
    for path in tqdm(data_paths):
        try:
            result = preprocessor.preprocess(path)
            fc_features_list.append(result['fc_features'])
        except Exception as e:
            print(f"Error processing {path}: {e}")
            continue
    
    fc_features = np.array(fc_features_list)
    labels = np.array(labels)
    
    return fc_features, labels


def create_data_loaders(X, y, train_split=0.7, val_split=0.15, batch_size=16, seed=42):
    """Split data and create DataLoaders"""
    np.random.seed(seed)
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    train_end = int(n_samples * train_split)
    val_end = int(n_samples * (train_split + val_split))
    
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    # Create datasets
    train_dataset = TensorDataset(
        torch.FloatTensor(X[train_idx]),
        torch.LongTensor(y[train_idx])
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X[val_idx]),
        torch.LongTensor(y[val_idx])
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X[test_idx]),
        torch.LongTensor(y[test_idx])
    )
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def train_model(config, data_dir="../data/raw/ds004302"):
    """
    Train a demo model with downloaded subjects
    
    NOTE: This is a DEMO to prove the full pipeline works.
    With only 4 subjects, the model will overfit.
    For production, you need 100+ subjects with real clinical labels.
    """
    
    print("=" * 70)
    print("TRAINING DEMO MODEL WITH 3 SUBJECTS")
    print("=" * 70)
    print()
    print("NOTE: This is a DEMO to show the full pipeline works.")
    print("With only 3 subjects, the model will overfit, but it demonstrates:")
    print("  1. Data preprocessing works")
    print("  2. Model training works")
    print("  3. Model versioning works")
    print("  4. API can load and use the model")
    print()
    print("For production, you need 100+ subjects with real clinical labels.")
    print("=" * 70)
    print()
    
    # Define our subjects with demo labels
    # NOTE: sub-30 has NaN in FC matrix (constant ROI timeseries), so we skip it
    data_dir = Path(data_dir)
    subjects = [
        ("sub-19/func/sub-19_task-speech_bold.nii.gz", 2),  # healthy (demo)
        ("sub-24/func/sub-24_task-speech_bold.nii.gz", 0),  # schizophrenia (demo)
        # ("sub-30/func/sub-30_task-speech_bold.nii.gz", 1),  # SKIP: has NaN values
        ("sub-40/func/sub-40_task-speech_bold.nii.gz", 1),  # bipolar (demo, changed from 2)
    ]
    
    # Preprocess all subjects
    print("Step 1: Preprocessing fMRI data...")
    preprocessor = AALPreprocessor()
    fc_features_list = []
    labels_list = []
    
    for subj_path, label in subjects:
        full_path = data_dir / subj_path
        print(f"  Processing {subj_path}...")
        try:
            result = preprocessor.preprocess(str(full_path))
            fc_features_list.append(result['fc_features'])
            labels_list.append(label)
            print(f"    ✓ Extracted {result['fc_features'].shape[0]} features")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            continue
    
    fc_features = np.array(fc_features_list)
    labels = np.array(labels_list)
    
    print(f"\nPreprocessed {len(fc_features)} subjects")
    print(f"Feature shape: {fc_features.shape}")
    print(f"Labels: {labels} (0=schizo, 1=bipolar, 2=healthy)")
    print()
    
    # Since we only have 3 subjects, we'll use 2 for training, 1 for validation
    print("Step 2: Creating train/val split...")
    print("  Training: 2 subjects")
    print("  Validation: 1 subject")
    print()
    
    # Simple split: first 2 for train, last 1 for val
    X_train = fc_features[:2]
    y_train = labels[:2]
    X_val = fc_features[2:3]
    y_val = labels[2:3]
    
    print(f"  Train features shape: {X_train.shape}")
    print(f"  Val features shape: {X_val.shape}")
    print()
    
    # Create dataloaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_val)
    )
    
    # For validation with batch size 1, we need to handle batch norm carefully
    # We'll set the model to eval mode during validation
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)  # Use both 2 samples
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # Override config for demo (fewer epochs)
    print("Step 3: Initializing model...")
    config['training']['epochs'] = 50  # More epochs since we have so little data
    config['training']['early_stopping_patience'] = 20
    
    # Create FCMLP model (proper architecture for deployment)
    model = FCMLP(
        input_dim=6670,
        hidden_dims=config['architecture']['hidden_dims'],
        n_classes=config['architecture']['n_classes'],
        dropout=config['architecture']['dropout']
    )
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    # Create trainer manually (simple model, not FCMLP)
    device = torch.device('cpu')  # Use CPU for small dataset to avoid CUDA issues
    print(f"Step 4: Training on {device}...")
    print()
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Train
    best_val_acc = 0.0
    best_model_state = model.state_dict().copy()
    train_history = []
    patience_counter = 0
    
    for epoch in range(config['training']['epochs']):
        # Train one epoch
        model.train()  # Important: BatchNorm needs train mode
        total_loss = 0.0
        for fc_features, labels in train_loader:
            fc_features = fc_features.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            logits = model(fc_features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        train_loss = total_loss / len(train_loader)
        
        # Evaluate - CRITICAL: Set to eval mode to handle single sample with BatchNorm
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for fc_features, labels in val_loader:
                fc_features = fc_features.to(device)
                labels = labels.to(device)
                
                logits = model(fc_features)
                loss = criterion(logits, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        val_loss = val_loss / len(val_loader)
        val_acc = correct / total if total > 0 else 0.0
        
        # Record history
        train_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'train_acc': 0.0
        })
        
        print(f"Epoch {epoch+1:2d}/{config['training']['epochs']}: "
              f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Print training summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best validation accuracy: {max([e['val_acc'] for e in train_history]):.3f}")
    print(f"Final training loss: {train_history[-1]['train_loss']:.4f}")
    print()
    
    # Save model to registry
    print("Step 5: Saving model to registry...")
    
    # Create models directory if it doesn't exist
    models_dir = Path("../models")
    models_dir.mkdir(exist_ok=True)
    
    # Save model weights with config
    import time
    version_str = f"v1.0-demo-{int(time.time())}"
    model_path = models_dir / f"fc_mlp_{version_str}.pth"
    
    # Save complete checkpoint matching FCMLPInference expectations
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_dim': 6670,
            'hidden_dims': config['architecture']['hidden_dims'],
            'n_classes': config['architecture']['n_classes'],
            'dropout': config['architecture']['dropout']
        }
    }
    torch.save(checkpoint, model_path)
    
    registry = ModelRegistry()
    
    # Create preprocessing config
    preproc_config = create_preprocessing_config()
    
    # Register model
    version_id = registry.register_model(
        model_path=str(model_path),
        version=version_str,
        preprocessing_config=preproc_config,
        training_metadata={
            'train_acc': train_history[-1]['train_acc'],
            'val_acc': train_history[-1]['val_acc'],
            'train_loss': train_history[-1]['train_loss'],
            'val_loss': train_history[-1]['val_loss'],
            'best_epoch': len(train_history),
            'n_train_subjects': 3,
            'n_val_subjects': 1,
            'dataset': 'OpenNeuro ds004302',
            'labels': 'Demo labels (not real clinical diagnoses)'
        },
        description='Demo model trained on 4 subjects from ds004302'
    )
    
    print(f"  ✓ Model saved with version: {version_id}")
    print()
    
    # Set as production model
    registry.set_active_version(version_id)
    print(f"  ✓ Set as active model")
    print()
    
    # Print final instructions
    print("=" * 70)
    print("SUCCESS! Demo model is ready to use")
    print("=" * 70)
    print()
    print("Next steps:")
    print("  1. Restart the API server:")
    print("     cd src/api && python3 app.py")
    print()
    print("  2. The API will now load this model automatically")
    print("     (no more mock predictions!)")
    print()
    print("  3. Test with the frontend - upload an fMRI file")
    print()
    print("IMPORTANT:")
    print("  - This model is trained on only 3 subjects, so it will overfit")
    print("  - The labels are DEMO labels, not real diagnoses")
    print("  - For production, collect 100+ subjects with real clinical labels")
    print("  - But this proves the entire pipeline works end-to-end!")
    print("=" * 70)
    
    return version_id


if __name__ == "__main__":
    # Load config
    config_path = Path(__file__).parent.parent / "configs" / "model_config.yaml"
    config = load_config(str(config_path))
    
    # Train demo model
    version_id = train_model(config)

