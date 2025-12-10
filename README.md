# fMRI Biomarker Detection System# To Download the Data(using the .sh file)



Production-grade system for detecting schizophrenia and bipolar disorder biomarkers from fMRI functional connectivity patterns.## Run this two commands in terminal



## 🎯 Overview1) chmod +x ds004302-1.0.1.sh

2) ./ds004302-1.0.1.sh 

This system provides:
- **AAL Atlas-based preprocessing**: 116 anatomically-defined ROIs (not PCA)
- **FC-MLP classifier**: 3-class model (schizophrenia, bipolar, healthy)
- **Literature-based explainability**: 16 hardcoded FC dysconnectivity patterns
- **FastAPI backend**: RESTful API with async processing
- **React frontend**: Upload, track, and visualize results
- **Model versioning**: Preprocessing-model coupling to prevent drift

## 📁 Project Structure

```
schizo-detect-biomarker/
├── src/
│   ├── data/
│   │   └── preprocessing.py       # AAL atlas, FC computation
│   ├── models/
│   │   ├── fc_mlp.py              # FC-MLP architecture
│   │   └── model_registry.py     # Version management
│   ├── inference/
│   │   └── explainer.py           # Clinical interpretation
│   └── api/
│       └── app.py                 # FastAPI backend
├── frontend/
│   └── src/
│       ├── App.jsx                # Main React app
│       └── components/            # UI components
├── experiments/                   # Experimental code (moved here)
├── configs/                       # YAML configurations
├── models/                        # Saved model weights
├── tests/                         # Unit tests
└── requirements.txt
```

## 🚀 Quick Start

### 1. Backend Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start API server
cd src/api
python app.py
# Server runs at http://localhost:8000
```

### 2. Frontend Setup

```bash
cd frontend

# Install Node.js dependencies
npm install

# Start development server
npm run dev
# Frontend runs at http://localhost:3000
```

### 3. Test with Sample Data

```bash
# Upload a sample fMRI file from ds004302
curl -X POST http://localhost:8000/api/upload \
  -F "file=@ds004302-1.0.1/sub-01/func/sub-01_task-speech_bold.nii.gz"

# Returns: {"job_id": "uuid", "status": "queued"}

# Check status
curl http://localhost:8000/api/status/<job_id>

# Get results when complete
curl http://localhost:8000/api/results/<job_id>
```

## 🧠 System Architecture

### Preprocessing Pipeline
1. **Validation**: Reject already-preprocessed data
2. **Motion correction**: Resample to 4mm isotropic
3. **ROI extraction**: AAL atlas (116 ROIs)
4. **Detrending**: Remove linear drift
5. **Temporal filtering**: Bandpass 0.01-0.1 Hz
6. **FC computation**: Pearson correlation → 6,670 features

### Model Architecture
- **Input**: 6,670 FC features (116×115/2)
- **Hidden layers**: 512 → 256 neurons
- **Output**: 3 classes (softmax)
- **Regularization**: Dropout (0.5), BatchNorm, L2

### Clinical Explainer
**Literature-based patterns** (no LLM):
- **Schizophrenia**: Frontal-thalamic hypoconnectivity, temporal-hippocampal hyperconnectivity, DMN disruption
- **Bipolar**: Amygdala-prefrontal hyperconnectivity, striatal-thalamic hyperconnectivity
- **Shared**: Temporal-parietal dysconnectivity, frontal interhemispheric disconnection

Each pattern includes:
- ROI pair indices
- Expected change (increased/decreased)
- Literature reference
- Clinical relevance

## 📊 API Endpoints

### `POST /api/upload`
Upload raw fMRI NIfTI file

**Request**: 
- `file`: NIfTI file (.nii or .nii.gz)

**Response**:
```json
{
  "job_id": "uuid",
  "status": "queued",
  "message": "File uploaded successfully"
}
```

### `GET /api/status/{job_id}`
Check processing status

**Response**:
```json
{
  "job_id": "uuid",
  "status": "preprocessing|completed|failed",
  "progress": 0.6,
  "message": "Extracting ROIs...",
  "result": {...}  // Available when completed
}
```

### `GET /api/results/{job_id}`
Get full analysis results

**Response**:
```json
{
  "prediction": {
    "predicted_label": "schizophrenia",
    "probabilities": {
      "schizophrenia": 0.65,
      "bipolar": 0.25,
      "healthy": 0.10
    },
    "confidence": 0.65
  },
  "clinical_interpretation": {
    "detected_patterns": [...],
    "risk_scores": {...},
    "summary": "...",
    "recommendation": "..."
  }
}
```

## 🔬 Training Your Own Model

```python
from src.data.preprocessing import AALPreprocessor
from src.models.fc_mlp import FCMLP, FCMLPTrainer
from src.models.model_registry import ModelRegistry, create_preprocessing_config
import torch
from torch.utils.data import DataLoader, TensorDataset

# 1. Preprocess training data
preprocessor = AALPreprocessor()
fc_features_list = []
labels_list = []

for subject_path, label in training_data:
    result = preprocessor.preprocess(subject_path)
    fc_features_list.append(result['fc_features'])
    labels_list.append(label)  # 0=schizophrenia, 1=bipolar, 2=healthy

# 2. Create DataLoader
X = torch.FloatTensor(fc_features_list)
y = torch.LongTensor(labels_list)
dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

# 3. Train model
model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=3)
trainer = FCMLPTrainer(model)

for epoch in range(100):
    loss = trainer.train_epoch(train_loader)
    print(f"Epoch {epoch}: Loss = {loss}")

# 4. Save model
trainer.save_model("models/saved_models/fc_mlp_v1.0.0.pt")

# 5. Register in model registry
registry = ModelRegistry()
preproc_config = create_preprocessing_config()
registry.register_model(
    model_path="models/saved_models/fc_mlp_v1.0.0.pt",
    version="v1.0.0-speech-aal116",
    preprocessing_config=preproc_config
)
```

## ⚠️ Current Limitations

1. **Dataset**: OpenNeuro ds004302 is a **speech task dataset**, NOT a clinical psychiatric cohort
2. **Labels**: Current dataset lacks disease labels - model training requires clinical data
3. **Motion correction**: Simplified (resampling only) - production should use SPM/FSL
4. **Validation**: Model predictions are **experimental** - not validated on clinical populations
5. **Async queue**: Using FastAPI BackgroundTasks - scale with Celery/Redis for production

## 🔮 Next Steps

### Data Collection
- [ ] Partner with clinical research centers for labeled fMRI data
- [ ] Collect resting-state fMRI (more suitable than task-based for biomarkers)
- [ ] Minimum 200+ subjects per class for robust training

### Model Improvements
- [ ] Integrate SPM12/FSL for motion correction
- [ ] Add framewise displacement QC metrics
- [ ] Implement dynamic FC (sliding window) features
- [ ] Try graph neural networks (GNN) for brain connectivity

### Deployment
- [ ] Docker containerization
- [ ] Add Celery worker for distributed preprocessing
- [ ] Implement caching layer (Redis)
- [ ] Add authentication & HIPAA compliance for clinical use

### Clinical Validation
- [ ] Cross-validation on held-out test set
- [ ] External validation on independent cohorts
- [ ] Compute sensitivity, specificity, ROC-AUC
- [ ] Clinical trial for prospective validation

## 📚 References

Key literature sources for FC patterns:
- Woodward et al. (2012). "Thalamocortical dysconnectivity in schizophrenia." *Biological Psychiatry*
- Strakowski et al. (2012). "The functional neuroanatomy of bipolar disorder." *Molecular Psychiatry*
- Sheffield & Barch (2016). "Transdiagnostic associations between functional brain network organization and psychopathology." *Biological Psychiatry*

## 📄 License

Research prototype - NOT for clinical use. Consult qualified healthcare professionals for psychiatric assessment.

## 👥 Contact

For questions or collaboration: [Your contact info]
