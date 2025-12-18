# Parkinson's Disease fMRI Training Guide

## Quick Start

### Step 1: Download Dataset

```bash
# From project root
bash scripts/download_parkinson_fmri.sh
```

This downloads the Parkinson's fMRI dataset (ds004392) from OpenNeuro to `data/parkinson_fmri/`.

**Expected download size**: ~2-5 GB (depends on dataset size)

### Step 2: Run Training

```bash
# From project root
python src/train/experiments/parkinson_fmri/train_parkinson_fc.py
```

**Training time**: ~10-20 minutes on CPU, ~5 minutes on GPU

### Step 3: Verify Production Model

If accuracy ≥ 70%, the model is automatically deployed:

```bash
ls -lh models/parkinson_fmri/
# Should show:
# - fc_mlp.pth (trained model)
# - config.json (model metadata)
```

### Step 4: Update Task Status

Once model is trained and deployed, update the task registry:

```python
# src/api/task_registry.py
'parkinson_fmri': {
    ...
    'status': 'production',  # Change from 'development'
    'enabled': True
}
```

### Step 5: Rebuild Backend

```bash
docker compose up -d --build backend
```

### Step 6: Test in Web UI

1. Open http://localhost:3000
2. Select "Parkinson's Detection (fMRI)" task
3. Upload a test fMRI file
4. View prediction and FC patterns

## Project Structure After Setup

```
schizo-detect-biomarker/
├── data/
│   └── parkinson_fmri/              # Dataset (after download)
│       ├── participants.tsv
│       ├── sub-001/
│       ├── sub-002/
│       └── ...
│
├── models/
│   ├── parkinson_fmri/              # Production model (after training)
│   │   ├── fc_mlp.pth              # Trained weights + feature mask
│   │   └── config.json             # Model metadata
│   └── experiments/
│       └── parkinson_fmri/          # All experiment checkpoints
│           └── parkinson_fc_mlp_*.pth
│
├── scripts/
│   └── download_parkinson_fmri.sh   # Dataset downloader
│
└── src/
    ├── train/experiments/
    │   └── parkinson_fmri/
    │       ├── train_parkinson_fc.py   # Training script
    │       └── README.md
    │
    ├── inference/
    │   └── parkinson_fc_explainer.py   # Already created (8 patterns)
    │
    └── api/
        └── task_registry.py            # Multi-task registry
```

## Key Features

### 1. Literature-Based ROI Selection

The training script selects ~45-50 Parkinson's-relevant ROIs:
- Motor cortex, SMA, Somatosensory
- Striatum (Putamen, Caudate, Pallidum) ← Most critical
- Thalamus
- Frontal executive regions
- Default Mode Network
- Cerebellum
- Temporal/Hippocampus

### 2. Feature Reduction

- Original: 6670 FC features (116×115/2)
- After selection: ~800-1000 features
- Reduction: ~85-88%

### 3. Automatic Production Deployment

If validation accuracy ≥ 70%:
- ✅ Model saved to `models/parkinson_fmri/fc_mlp.pth`
- ✅ Config file generated
- ✅ Feature mask included in checkpoint
- ✅ Ready for API deployment

## Troubleshooting

### Dataset Download Issues

```bash
# Check AWS CLI is installed
pip install awscli

# Manual download if needed
aws s3 sync --no-sign-request s3://openneuro.org/ds004392 data/parkinson_fmri/
```

### Training Issues

**Issue**: "Module not found"
```bash
# Ensure you're in project root
cd /home/yuxuan/fMRI_data_pipeline/schizo-detect-biomarker
python src/train/experiments/parkinson_fmri/train_parkinson_fc.py
```

**Issue**: "Dataset not found"
```bash
# Check dataset location
ls data/parkinson_fmri/participants.tsv
```

**Issue**: Low accuracy (<60%)
- Check class balance in dataset
- Verify ROI selection is appropriate
- Try adjusting learning rate or hidden dims

### Deployment Issues

**Issue**: Task not showing in frontend
```bash
# 1. Check task registry status
grep -A5 "parkinson_fmri" src/api/task_registry.py

# 2. Rebuild backend
docker compose up -d --build backend

# 3. Check logs
docker compose logs backend | grep parkinson
```

## Next Steps After Training

1. **Compare with Schizophrenia Model**
   - Parkinson's expected accuracy: >70%
   - Schizophrenia accuracy: ~72%
   - Parkinson's should be higher due to clearer FC biomarkers

2. **Clinical Validation**
   - Test on held-out subjects
   - Compare FC patterns with literature
   - Validate detected patterns match known PD abnormalities

3. **Production Monitoring**
   - Track prediction accuracy
   - Monitor inference time
   - Collect user feedback

4. **Future Enhancements**
   - Add severity prediction (UPDRS scores)
   - Integrate with structural MRI (future)
   - Multi-modal fusion

## References

See `src/train/experiments/parkinson_fmri/README.md` for detailed literature references.
