"""
Training Utilities
Shared functions for data splitting, DataLoader creation, and training helpers
"""

import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.model_selection import train_test_split


def create_data_splits(X, y, subject_ids, groups, test_size=0.15, val_size=0.15, random_seed=42):
    """
    Split data into train/val/test sets with stratification
    
    Args:
        X: Features (n_subjects, n_features)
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
    """
    Create PyTorch DataLoaders for train/val/test
    
    Args:
        splits: Dictionary with train/val/test data splits
        batch_size: Batch size for DataLoaders
        
    Returns:
        train_loader, val_loader, test_loader
    """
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
    """
    Compute class weights for imbalanced data
    
    Args:
        y_train: Training labels (n_samples,)
        
    Returns:
        Tensor: Class weights for loss function
    """
    class_counts = np.bincount(y_train)
    total = len(y_train)
    weights = total / (len(class_counts) * class_counts)
    return torch.FloatTensor(weights)
