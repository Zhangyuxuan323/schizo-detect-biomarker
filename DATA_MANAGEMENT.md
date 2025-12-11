# Data Management Guide

## Dataset Overview: ds004302

**Study**: Brain correlates of speech perception in schizophrenia  
**Published**: Soler-Vidal et al., PLOS ONE (2022)  
**Source**: OpenNeuro (https://openneuro.org/datasets/ds004302)  
**Size**: ~10-15 GB (71 subjects × ~150 MB each)

### Dataset Composition

| Group | Description | Count | Label |
|-------|-------------|-------|-------|
| HC | Healthy Controls | 25 | 0 |
| AVH- | Schizophrenia without auditory hallucinations | 23 | 1 |
| AVH+ | Schizophrenia with auditory hallucinations | 23 | 1 |
| **Total** | | **71** | |

**Note**: For binary classification (HC vs Schizophrenia), combine AVH- and AVH+ into single class (46 subjects).

---

## 🚫 Why Data is NOT in Git

Raw fMRI data is **excluded from version control** because:
- **Size**: 10-15 GB is too large for Git
- **Privacy**: Medical imaging data requires special handling
- **Reproducibility**: Data is publicly available on OpenNeuro
- **Bandwidth**: Cloning repo would be extremely slow

---

## 📥 How to Download Data

### Option 1: Download Full Dataset (Recommended for Training)

```bash
# From project root
chmod +x ds004302-1.0.1.sh
./ds004302-1.0.1.sh

# This downloads to: ds004302-1.0.1/
# Time: ~30-60 minutes (depending on connection)
# Size: ~10-15 GB
```

### Option 2: Download Metadata Only (For Development)

```bash
# Just get participant info and structure
mkdir -p ds004302-1.0.1
curl https://s3.amazonaws.com/openneuro.org/ds004302/participants.tsv \
  -o ds004302-1.0.1/participants.tsv
curl https://s3.amazonaws.com/openneuro.org/ds004302/README \
  -o ds004302-1.0.1/README

# Now you can develop/test without full dataset
```

### Option 3: Download Sample Subjects Only (For Quick Testing)

```bash
# Download just 3 subjects for testing pipeline
mkdir -p ds004302-1.0.1

# 1 Healthy control
curl --create-dirs \
  https://s3.amazonaws.com/openneuro.org/ds004302/sub-19/func/sub-19_task-speech_bold.nii.gz \
  -o ds004302-1.0.1/sub-19/func/sub-19_task-speech_bold.nii.gz

# 1 Schizophrenia without hallucinations
curl --create-dirs \
  https://s3.amazonaws.com/openneuro.org/ds004302/sub-30/func/sub-30_task-speech_bold.nii.gz \
  -o ds004302-1.0.1/sub-30/func/sub-30_task-speech_bold.nii.gz

# 1 Schizophrenia with hallucinations
curl --create-dirs \
  https://s3.amazonaws.com/openneuro.org/ds004302/sub-55/func/sub-55_task-speech_bold.nii.gz \
  -o ds004302-1.0.1/sub-55/func/sub-55_task-speech_bold.nii.gz
```

---

## 💡 Recommended Workflow for Team

### For API Development (No data needed)
```bash
# Just work on code - use mock predictions
docker compose up -d
# Test with any .nii.gz file or use frontend
```

### For Model Training (Need full dataset)
```bash
# One-time download
./ds004302-1.0.1.sh

# Train model
cd src
python train.py

# Model saved to models/ and registered
```

### For Testing Preprocessing (Need sample data)
```bash
# Download 3 sample subjects (Option 3 above)
# Test preprocessing pipeline
python tests/test_system.py
```

---

## 📁 Data Directory Structure

```
ds004302-1.0.1/          # ← NOT in Git (in .gitignore)
├── README
├── participants.tsv      # Labels: HC, AVH-, AVH+
├── participants.json
├── dataset_description.json
├── sub-01/
│   ├── anat/
│   │   └── sub-01_T1w.nii.gz      (~50 MB)
│   └── func/
│       └── sub-01_task-speech_bold.nii.gz  (~150 MB)
├── sub-02/
│   └── ...
└── sub-77/
    └── ...

Total: ~10-15 GB
```

---

## 🔐 Data Integrity

### Checksum Verification (Optional)

OpenNeuro provides checksums for data integrity:

```bash
# After downloading, verify (if checksums provided)
cd ds004302-1.0.1
# Check for checksum files and verify
```

---

## 🗑️ Cleaning Up

To free up disk space after training:

```bash
# Remove downloaded data (model is already trained and saved)
rm -rf ds004302-1.0.1/

# Keep only:
# - models/*.pth (trained model weights)
# - models/registry.json (model metadata)
```

---

## 🚀 Cloud Storage Alternative (Future)

For teams, consider hosting preprocessed data:

1. **Preprocess once** → Save FC features (71 × 6670 = ~2 MB)
2. **Upload to cloud** → AWS S3, Google Drive, Dropbox
3. **Team downloads** → Just preprocessed features, not raw fMRI

**Benefit**: Download 2 MB instead of 15 GB!

### Example: Preprocessing to Features

```bash
# Run once
python src/preprocess_all.py \
  --input ds004302-1.0.1/ \
  --output data/processed/fc_features.npz

# Uploads data/processed/fc_features.npz (2 MB) to cloud
# Team downloads just this file for training
```

---

## 📊 Storage Requirements Summary

| Task | Data Needed | Size | Download Time |
|------|-------------|------|---------------|
| API Development | None (mock mode) | 0 MB | Instant |
| Pipeline Testing | 3 sample subjects | ~450 MB | 5-10 min |
| Model Training | Full dataset | ~15 GB | 30-60 min |
| Using Trained Model | Model weights only | ~50 MB | 1 min |

---

## ❓ FAQ

**Q: Do I need to download data to run the API?**  
A: No - API works in mock mode without data, or loads pre-trained model.

**Q: Where should I store the downloaded data?**  
A: In project root: `ds004302-1.0.1/` (already in .gitignore)

**Q: Can I delete the data after training?**  
A: Yes - once model is trained and saved to `models/`, you can delete raw data.

**Q: How do I get the latest dataset version?**  
A: Check OpenNeuro: https://openneuro.org/datasets/ds004302

---

## 📚 Citation

If you use this dataset, please cite:

```bibtex
@article{soler2022brain,
  title={Brain correlates of speech perception in schizophrenia patients with and without auditory hallucinations},
  author={Soler-Vidal, Joan and Fuentes-Claramonte, Paola and others},
  journal={PLOS ONE},
  volume={17},
  number={12},
  pages={e0276975},
  year={2022},
  publisher={Public Library of Science}
}
```
