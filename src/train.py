"""
Training Script for FC-MLP Binary Classifier
Trains on OpenNeuro ds004302: Healthy Controls vs Schizophrenia
Uses REAL clinical labels from peer-reviewed study
"""

import sys
from pathlib import Path
from datetime import datetime

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import hashlib
import json

from data.preprocessing import AALPreprocessor
from models.fc_mlp import FCMLP
from models.model_registry import ModelRegistry, create_preprocessing_config


def load_config(config_path: Path = None):
    """Load training configuration"""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "model_config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_dataset_labels(dataset_dir: Path):
    """
    Load real clinical labels from participants.tsv
    
    Args:
        dataset_dir: Path to ds004302-1.0.1 directory
    
    Returns:
        DataFrame with columns: subject_id, label, group
    """
    participants_file = dataset_dir / "participants.tsv"
    
    if not participants_file.exists():
        raise FileNotFoundError(
            f"participants.tsv not found at {participants_file}\n"
            f"Please download dataset first:\n"
            f"  ./download_data.sh (Option 3) or ./ds004302-1.0.1.sh"
        )
    
    # Read TSV file
    df = pd.read_csv(participants_file, sep='\t')
    
    # Map groups to binary labels
    # HC (Healthy Control) = 0
    # AVH- and AVH+ (Schizophrenia) = 1
    label_map = {
        'HC': 0,      # Healthy
        'AVH-': 1,    # Schizophrenia without hallucinations
        'AVH+': 1     # Schizophrenia with hallucinations
    }
    
    df['label'] = df['group'].map(label_map)
    df['subject_id'] = df['participant_id']
    
    return df[['subject_id', 'label', 'group']]


def discover_functional_data(dataset_dir: Path, labels_df: pd.DataFrame):
    """
    Find all functional MRI files and match with labels
    
    Args:
        dataset_dir: Path to ds004302-1.0.1 directory
        labels_df: DataFrame with subject labels
    
    Returns:
        List of tuples: (file_path, label, subject_id, group_name)
    """
    dataset_entries = []
    
    for _, row in labels_df.iterrows():
        subject_id = row['subject_id']
        label = row['label']
        group = row['group']
        
        # Look for functional data
        func_file = dataset_dir / subject_id / "func" / f"{subject_id}_task-speech_bold.nii.gz"
        
        if func_file.exists():
            dataset_entries.append((func_file, label, subject_id, group))
        else:
            print(f"  ⚠️  Warning: No functional data found for {subject_id}")
    
    return dataset_entries


def compute_cache_key(dataset_entries):
    """
    Compute a hash key for the dataset to detect changes
    
    Args:
        dataset_entries: List of (file_path, label, subject_id, group)
    
    Returns:
        str: MD5 hash of dataset configuration
    """
    # Sort entries for consistent hashing
    sorted_entries = sorted(dataset_entries, key=lambda x: x[2])  # Sort by subject_id
    
    # Create a string representation
    cache_str = json.dumps([
        (str(path), label, subj_id, group) 
        for path, label, subj_id, group in sorted_entries
    ], sort_keys=True)
    
    return hashlib.md5(cache_str.encode()).hexdigest()


def load_preprocessed_cache(cache_dir: Path):
    """
    Load preprocessed features from cache
    
    Args:
        cache_dir: Directory containing cache files
    
    Returns:
        dict: Cached data or None if invalid/missing
    """
    cache_file = cache_dir / "preprocessed_fc_features.npz"
    metadata_file = cache_dir / "preprocessing_metadata.json"
    
    if not cache_file.exists() or not metadata_file.exists():
        return None
    
    try:
        # Load metadata
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Load cached features
        cached_data = np.load(cache_file)
        
        return {
            'fc_features': cached_data['fc_features'],
            'labels': cached_data['labels'],
            'subject_ids': cached_data['subject_ids'].tolist(),
            'groups': cached_data['groups'].tolist(),
            'cache_key': metadata['cache_key'],
            'timestamp': metadata['timestamp'],
            'n_subjects': metadata['n_subjects']
        }
    except Exception as e:
        print(f"  ⚠️  Failed to load cache: {e}")
        return None


def save_preprocessed_cache(cache_dir: Path, fc_features, labels, subject_ids, groups, cache_key):
    """
    Save preprocessed features to cache
    
    Args:
        cache_dir: Directory to save cache files
        fc_features: Array (n_subjects, 6670)
        labels: Array (n_subjects,)
        subject_ids: List of subject IDs
        groups: List of group names
        cache_key: MD5 hash of dataset configuration
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    cache_file = cache_dir / "preprocessed_fc_features.npz"
    metadata_file = cache_dir / "preprocessing_metadata.json"
    
    # Save features
    np.savez_compressed(
        cache_file,
        fc_features=fc_features,
        labels=labels,
        subject_ids=np.array(subject_ids),
        groups=np.array(groups)
    )
    
    # Save metadata
    metadata = {
        'cache_key': cache_key,
        'timestamp': datetime.now().isoformat(),
        'n_subjects': len(fc_features),
        'feature_shape': fc_features.shape,
        'label_distribution': {
            'class_0': int(np.sum(labels == 0)),
            'class_1': int(np.sum(labels == 1))
        }
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  ✓ Preprocessing cache saved to {cache_dir}")


def preprocess_all_subjects(dataset_entries, max_subjects=None, force_preprocess=False, cache_dir=None):
    """
    Preprocess all subjects and extract FC features (with caching)
    
    Args:
        dataset_entries: List of (file_path, label, subject_id, group)
        max_subjects: Optional limit for testing (None = all subjects)
        force_preprocess: If True, ignore cache and reprocess
        cache_dir: Directory for caching (default: PROJECT_ROOT/data/cache)
    
    Returns:
        fc_features: Array (n_subjects, 6670)
        labels: Array (n_subjects,)
        subject_ids: List of subject IDs
        groups: List of group names
    """
    # Set up cache directory
    if cache_dir is None:
        cache_dir = PROJECT_ROOT / "data" / "cache"
    
    # Limit for testing if specified
    if max_subjects:
        dataset_entries = dataset_entries[:max_subjects]
    
    # Compute cache key
    cache_key = compute_cache_key(dataset_entries)
    
    # Try to load from cache
    if not force_preprocess:
        print(f"\nChecking for preprocessing cache...")
        cached_data = load_preprocessed_cache(cache_dir)
        
        if cached_data is not None:
            if cached_data['cache_key'] == cache_key:
                print(f"  ✓ Valid cache found! (saved: {cached_data['timestamp']})")
                print(f"  ✓ Loaded {cached_data['n_subjects']} preprocessed subjects")
                print(f"  ⚡ Skipping 2-hour preprocessing step!\n")
                
                return (
                    cached_data['fc_features'],
                    cached_data['labels'],
                    cached_data['subject_ids'],
                    cached_data['groups']
                )
            else:
                print(f"  ⚠️  Cache key mismatch - dataset has changed")
                print(f"  → Will reprocess all subjects\n")
        else:
            print(f"  ℹ️  No cache found - will preprocess all subjects\n")
    else:
        print(f"\n⚠️  Force preprocessing enabled - ignoring cache\n")
    
    # No valid cache - proceed with preprocessing
    preprocessor = AALPreprocessor()
    
    fc_features_list = []
    labels_list = []
    subject_ids_list = []
    groups_list = []
    
    print(f"\n{'='*70}")
    print(f"PREPROCESSING {len(dataset_entries)} SUBJECTS")
    print(f"{'='*70}\n")
    
    for file_path, label, subject_id, group in tqdm(dataset_entries, desc="Processing"):
        try:
            result = preprocessor.preprocess(str(file_path))
            fc_features = result['fc_features']
            
            # Check for invalid values
            if np.any(np.isnan(fc_features)) or np.any(np.isinf(fc_features)):
                print(f"  ⚠️  Skipping {subject_id}: Contains NaN/Inf values")
                continue
            
            fc_features_list.append(fc_features)
            labels_list.append(label)
            subject_ids_list.append(subject_id)
            groups_list.append(group)
            
        except Exception as e:
            print(f"  ❌ Error processing {subject_id}: {e}")
            continue
    
    fc_features = np.array(fc_features_list)
    labels = np.array(labels_list)
    
    print(f"\n{'='*70}")
    print(f"PREPROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Successfully processed: {len(fc_features)} subjects")
    print(f"Feature shape: {fc_features.shape}")
    print(f"Label distribution:")
    print(f"  Class 0 (Healthy): {np.sum(labels == 0)} subjects")
    print(f"  Class 1 (Schizophrenia): {np.sum(labels == 1)} subjects")
    print()
    
    # Save to cache for future runs
    save_preprocessed_cache(cache_dir, fc_features, labels, subject_ids_list, groups_list, cache_key)
    
    return fc_features, labels, subject_ids_list, groups_list


def create_data_splits(X, y, subject_ids, groups, test_size=0.15, val_size=0.15, random_seed=42):
    """
    Split data into train/val/test sets with stratification
    
    Args:
        X: Features (n_subjects, 6670)
        y: Labels (n_subjects,)
        subject_ids: List of subject IDs
        groups: List of group names
        test_size: Proportion for test set
        val_size: Proportion for validation set (from remaining after test)
        random_seed: Random seed for reproducibility
    
    Returns:
        Dictionary with train/val/test splits
    """
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test, ids_temp, ids_test, grp_temp, grp_test = train_test_split(
        X, y, subject_ids, groups,
        test_size=test_size,
        stratify=y,
        random_state=random_seed
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val, ids_train, ids_val, grp_train, grp_val = train_test_split(
        X_temp, y_temp, ids_temp, grp_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=random_seed
    )
    
    print(f"{'='*70}")
    print(f"DATA SPLITS")
    print(f"{'='*70}")
    print(f"Training set:   {len(X_train)} subjects (Class 0: {np.sum(y_train==0)}, Class 1: {np.sum(y_train==1)})")
    print(f"Validation set: {len(X_val)} subjects (Class 0: {np.sum(y_val==0)}, Class 1: {np.sum(y_val==1)})")
    print(f"Test set:       {len(X_test)} subjects (Class 0: {np.sum(y_test==0)}, Class 1: {np.sum(y_test==1)})")
    print()
    
    return {
        'X_train': X_train, 'y_train': y_train, 'ids_train': ids_train, 'grp_train': grp_train,
        'X_val': X_val, 'y_val': y_val, 'ids_val': ids_val, 'grp_val': grp_val,
        'X_test': X_test, 'y_test': y_test, 'ids_test': ids_test, 'grp_test': grp_test
    }


def create_dataloaders(splits, batch_size=16):
    """Create PyTorch DataLoaders"""
    train_dataset = TensorDataset(
        torch.FloatTensor(splits['X_train']),
        torch.LongTensor(splits['y_train'])
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(splits['X_val']),
        torch.LongTensor(splits['y_val'])
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(splits['X_test']),
        torch.LongTensor(splits['y_test'])
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def compute_class_weights(y_train):
    """Compute class weights for imbalanced data"""
    class_counts = np.bincount(y_train)
    total = len(y_train)
    weights = total / (len(class_counts) * class_counts)
    return torch.FloatTensor(weights)


def train_model(config, data_dir=None):
    """
    Main training function
    
    Args:
        config: Training configuration dict
        data_dir: Path to dataset (default: PROJECT_ROOT/ds004302-1.0.1)
    """
    print(f"\n{'='*70}")
    print(f"FC-MLP BINARY CLASSIFIER TRAINING")
    print(f"{'='*70}")
    print(f"Task: Healthy Controls vs Schizophrenia")
    print(f"Dataset: OpenNeuro ds004302")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    
    # Set dataset directory
    if data_dir is None:
        data_dir = PROJECT_ROOT / "ds004302-1.0.1"
    else:
        data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_dir}\n"
            f"Please download the dataset first:\n"
            f"  Option 1: ./download_data.sh\n"
            f"  Option 2: ./ds004302-1.0.1.sh"
        )
    
    # Load labels
    print("Step 1: Loading dataset labels...")
    labels_df = load_dataset_labels(data_dir)
    print(f"  ✓ Loaded labels for {len(labels_df)} subjects")
    print(f"    - Healthy Controls (HC): {np.sum(labels_df['label'] == 0)}")
    print(f"    - Schizophrenia (AVH-/AVH+): {np.sum(labels_df['label'] == 1)}")
    print()
    
    # Discover functional data
    print("Step 2: Discovering functional MRI files...")
    dataset_entries = discover_functional_data(data_dir, labels_df)
    print(f"  ✓ Found {len(dataset_entries)} subjects with functional data")
    print()
    
    # Preprocess all subjects (with caching)
    print("Step 3: Preprocessing fMRI data...")
    fc_features, labels, subject_ids, groups = preprocess_all_subjects(
        dataset_entries,
        force_preprocess=False,  # Set to True to ignore cache
        cache_dir=PROJECT_ROOT / "data" / "cache"
    )
    
    # Create train/val/test splits
    print("Step 4: Creating data splits...")
    splits = create_data_splits(
        fc_features, labels, subject_ids, groups,
        test_size=config['dataset']['test_split'],
        val_size=config['dataset']['val_split'],
        random_seed=config['dataset']['random_seed']
    )
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        splits,
        batch_size=config['training']['batch_size']
    )
    
    # Compute class weights for imbalanced data
    class_weights = compute_class_weights(splits['y_train'])
    print(f"Class weights: {class_weights.numpy()}")
    print()
    
    # Initialize model
    print("Step 5: Initializing model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    # Binary classification
    model = FCMLP(
        input_dim=6670,
        hidden_dims=config['architecture']['hidden_dims'],
        n_classes=2,  # Binary: Healthy vs Schizophrenia
        dropout=config['architecture']['dropout']
    )
    model = model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model initialized: {n_params:,} parameters")
    print()
    
    # Training setup
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=10,
        factor=0.5,
        verbose=True
    )
    
    # Training loop
    print(f"Step 6: Training model...")
    print(f"  Epochs: {config['training']['epochs']}")
    print(f"  Early stopping patience: {config['callbacks']['early_stopping']['patience']}")
    print()
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    train_history = []
    
    for epoch in range(config['training']['epochs']):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for fc_features, batch_labels in train_loader:
            fc_features = fc_features.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(fc_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == batch_labels).sum().item()
            train_total += batch_labels.size(0)
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for fc_features, batch_labels in val_loader:
                fc_features = fc_features.to(device)
                batch_labels = batch_labels.to(device)
                
                outputs = model(fc_features)
                loss = criterion(outputs, batch_labels)
                
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == batch_labels).sum().item()
                val_total += batch_labels.size(0)
        
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Record history
        train_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc
        })
        
        # Print progress
        print(f"Epoch {epoch+1:3d}/{config['training']['epochs']}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f} | "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"  → New best model (val_acc: {val_acc:.3f})")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['callbacks']['early_stopping']['patience']:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Final evaluation on test set
    print(f"\n{'='*70}")
    print("FINAL EVALUATION ON TEST SET")
    print(f"{'='*70}\n")
    
    model.eval()
    test_preds = []
    test_probs = []
    test_labels_list = []
    
    with torch.no_grad():
        for fc_features, batch_labels in test_loader:
            fc_features = fc_features.to(device)
            outputs = model(fc_features)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            test_preds.extend(preds.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
            test_labels_list.extend(batch_labels.numpy())
    
    test_preds = np.array(test_preds)
    test_probs = np.array(test_probs)
    test_labels_array = np.array(test_labels_list)
    
    # Metrics
    test_acc = np.mean(test_preds == test_labels_array)
    test_auc = roc_auc_score(test_labels_array, test_probs[:, 1])
    
    print("Classification Report:")
    print(classification_report(
        test_labels_array, test_preds,
        target_names=['Healthy', 'Schizophrenia']
    ))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(test_labels_array, test_preds)
    print(cm)
    print()
    
    print(f"Test Accuracy: {test_acc:.3f}")
    print(f"Test ROC-AUC: {test_auc:.3f}")
    print()
    
    # Save model
    print(f"{'='*70}")
    print("SAVING MODEL")
    print(f"{'='*70}\n")
    
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    
    version_str = f"v1.0-binary-{int(time.time())}"
    model_path = models_dir / f"fc_mlp_{version_str}.pth"
    
    # Save checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_dim': 6670,
            'hidden_dims': config['architecture']['hidden_dims'],
            'n_classes': 2,
            'dropout': config['architecture']['dropout']
        }
    }
    torch.save(checkpoint, model_path)
    print(f"  ✓ Model weights saved: {model_path}")
    
    # Register in model registry
    registry = ModelRegistry(registry_path=str(PROJECT_ROOT / "models" / "registry.json"))
    preproc_config = create_preprocessing_config()
    
    version_id = registry.register_model(
        model_path=str(model_path),
        version=version_str,
        preprocessing_config=preproc_config,
        training_metadata={
            'task': 'binary_classification',
            'classes': ['healthy', 'schizophrenia'],
            'train_acc': train_history[-1]['train_acc'],
            'val_acc': best_val_acc,
            'test_acc': test_acc,
            'test_auc': test_auc,
            'n_train': len(splits['X_train']),
            'n_val': len(splits['X_val']),
            'n_test': len(splits['X_test']),
            'best_epoch': len(train_history),
            'dataset': 'OpenNeuro ds004302',
            'dataset_version': '1.0.1',
            'trained_at': datetime.now().isoformat()
        },
        description=f'Binary classifier (HC vs Schizophrenia) trained on {len(fc_features)} subjects'
    )
    
    print(f"  ✓ Model registered: {version_id}")
    
    # Set as active
    registry.set_active_version(version_id)
    print(f"  ✓ Set as active model")
    print()
    
    # Final summary
    print(f"{'='*70}")
    print("TRAINING COMPLETE ✓")
    print(f"{'='*70}")
    print(f"Model: {version_id}")
    print(f"Test Accuracy: {test_acc:.3f}")
    print(f"Test ROC-AUC: {test_auc:.3f}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    
    print("Next steps:")
    print("  1. Restart the API: docker compose restart backend")
    print("  2. Test with frontend or curl")
    print("  3. Model will automatically load from registry")
    print()
    
    return version_id, {
        'test_acc': test_acc,
        'test_auc': test_auc,
        'history': train_history
    }


if __name__ == "__main__":
    # Load configuration
    config = load_config()
    
    # Update config for binary classification
    config['architecture']['n_classes'] = 2
    config['class_labels'] = {
        0: "healthy",
        1: "schizophrenia"
    }
    
    # Train model
    try:
        version_id, metrics = train_model(config)
        print(f"\n✓ SUCCESS: Model {version_id} ready for deployment")
    except Exception as e:
        print(f"\n❌ ERROR: Training failed")
        print(f"   {str(e)}")
        raise
