"""
Data Loading Utilities
Shared functions for loading, discovering, and preprocessing fMRI data
"""

import sys
from pathlib import Path
from datetime import datetime

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import hashlib
import json
from tqdm import tqdm

from src.preprocessing.aal_preprocessor import AALPreprocessor


def load_dataset_labels(dataset_dir: Path, dataset_type: str = 'schizophrenia'):
    """
    Load clinical labels from participants.tsv
    
    Args:
        dataset_dir: Path to dataset directory (ds004302 or ds004392)
        dataset_type: 'schizophrenia' or 'parkinson'
    
    Returns:
        DataFrame with columns: subject_id, label, group
    """
    participants_file = dataset_dir / "participants.tsv"
    
    if not participants_file.exists():
        raise FileNotFoundError(
            f"participants.tsv not found at {participants_file}\n"
            f"Please download dataset first"
        )
    
    # Read TSV file
    df = pd.read_csv(participants_file, sep='\t')
    
    if dataset_type == 'schizophrenia':
        # Map groups to binary labels for schizophrenia dataset (ds004302)
        # HC (Healthy Control) = 0
        # AVH- and AVH+ (Schizophrenia) = 1
        label_map = {
            'HC': 0,      # Healthy
            'AVH-': 1,    # Schizophrenia without hallucinations
            'AVH+': 1     # Schizophrenia with hallucinations
        }
        df['label'] = df['group'].map(label_map)
        
    elif dataset_type == 'parkinson':
        # Map groups for Parkinson's dataset (ds004392)
        # Typically: 'control' or 'HC' = 0, 'patient' or 'PD' = 1
        # Check actual group names in the dataset
        if 'group' in df.columns:
            # Try common Parkinson's dataset labels
            label_map = {
                'control': 0,
                'Control': 0,
                'HC': 0,
                'healthy': 0,
                'patient': 1,
                'Patient': 1,
                'PD': 1,
                'parkinson': 1,
                'Parkinson': 1
            }
            df['label'] = df['group'].map(label_map)
        else:
            # If no 'group' column, check for 'diagnosis' or similar
            for col in ['diagnosis', 'condition', 'status']:
                if col in df.columns:
                    df['label'] = df[col].apply(lambda x: 0 if 'control' in str(x).lower() or 'hc' in str(x).lower() else 1)
                    break
    
    df['subject_id'] = df['participant_id']
    
    return df[['subject_id', 'label', 'group']]


def discover_functional_data(dataset_dir: Path, labels_df: pd.DataFrame):
    """
    Find all functional MRI files and match with labels
    
    Supports multiple BIDS dataset structures:
    - Without sessions: sub-XX/func/sub-XX_task-*_bold.nii.gz
    - With sessions: sub-XX/ses-01/func/sub-XX_ses-01_task-*_bold.nii.gz
    
    Args:
        dataset_dir: Path to BIDS dataset directory
        labels_df: DataFrame with subject labels
    
    Returns:
        List of tuples: (file_path, label, subject_id, group_name)
    """
    dataset_entries = []
    
    for _, row in labels_df.iterrows():
        subject_id = row['subject_id']
        label = row['label']
        group = row['group']
        
        # Try multiple patterns to find functional data
        func_file = None
        
        # Pattern 1: Without session (schizophrenia dataset)
        # sub-XX/func/sub-XX_task-speech_bold.nii.gz
        pattern1 = dataset_dir / subject_id / "func" / f"{subject_id}_task-speech_bold.nii.gz"
        if pattern1.exists():
            func_file = pattern1
        
        # Pattern 2: With session, task-rest (Parkinson's dataset)
        # sub-XX/ses-01/func/sub-XX_ses-01_task-rest_bold.nii.gz
        if func_file is None:
            pattern2 = dataset_dir / subject_id / "ses-01" / "func" / f"{subject_id}_ses-01_task-rest_bold.nii.gz"
            if pattern2.exists():
                func_file = pattern2
        
        # Pattern 3: Generic - find any *_bold.nii.gz in func directory
        if func_file is None:
            # Search in both possible locations
            for func_dir in [
                dataset_dir / subject_id / "func",
                dataset_dir / subject_id / "ses-01" / "func"
            ]:
                if func_dir.exists():
                    bold_files = list(func_dir.glob("*_bold.nii.gz"))
                    if bold_files:
                        func_file = bold_files[0]  # Take first match
                        break
        
        if func_file:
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
        'feature_shape': list(fc_features.shape),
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
