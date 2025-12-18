# Explanation Feature Architecture & Data Flow

**Date:** December 18, 2025  
**Purpose:** Document how model explanations are generated and displayed

---

## 📊 High-Level Architecture

```
User Upload → Backend API → Explainer → Frontend Display
   (fMRI)       (app.py)    (inference/)    (RiskReport.jsx)
```

---

## 🔍 Detailed Dependency Chain

### **1. Configuration Layer** (`src/api/task_registry.py`)

Defines which explainer to use for each task:

```python
TASK_REGISTRY = {
    'schizophrenia_fmri': {
        'explainer_class': 'SchizophreniaFCExplainer',
        'explainer_module': 'inference.schizophrenia_explainer',
        ...
    },
    'parkinson_fmri': {
        'explainer_class': 'ParkinsonFCExplainer',
        'explainer_module': 'inference.parkinson_fc_explainer',
        ...
    }
}
```

**Location:** `src/api/task_registry.py` (lines 14-62)

---

### **2. Explainer Loading** (`src/api/app.py`)

When app starts, it dynamically loads explainers:

```python
# In load_task_components() - line 137-145
explainer_module = importlib.import_module(config['explainer_module'])
ExplainerClass = getattr(explainer_module, config['explainer_class'])
components['explainer'] = ExplainerClass()  # Instantiate
```

**Location:** `src/api/app.py` (lines 137-145)

---

### **3. Explainer Execution** (`src/api/app.py`)

During inference, explainer is called with FC matrix and model:

```python
# In process_upload() background task - line 556-567
if explainer is not None:
    interpretation = explainer.interpret(
        fc_matrix,              # Full 116x116 connectivity matrix
        fc_features=fc_features, # Selected features (e.g., 2110 or 4114)
        model=model,             # PyTorch model for gradients
        use_shap=True            # Enable gradient-based importance
    )
```

**Location:** `src/api/app.py` (lines 556-567)

**What gets passed:**
- `fc_matrix`: Full 116×116 correlation matrix (all brain connections)
- `fc_features`: Selected feature vector (2110 for Schizophrenia, 4114 for Parkinson's)
- `model`: Trained PyTorch FC-MLP model
- `use_shap=True`: Flag to compute gradient-based importance

---

### **4. Explainer Implementation** (`src/inference/*.py`)

Two active explainers, both inherit from `BaseExplainer`:

#### **A. Parkinson's Explainer**
**File:** `src/inference/parkinson_fc_explainer.py` (606 lines)

**Key Methods:**
1. `interpret(fc_matrix, fc_features, model, use_shap)` - Main entry point
2. `_detect_literature_patterns(fc_matrix)` - Finds known Parkinson's patterns (8 patterns)
3. `_compute_model_importance(model, fc_features)` - **Gradient-based importance** (top 10)
4. `_build_feature_mapping()` - Maps 6670 connections → ROI names
5. `get_connection_name(idx)` - Returns (ROI_i, ROI_j, i, j) tuple

**Gradient Importance Algorithm (lines 303-327):**
```python
def _compute_model_importance(self, model, fc_features, n_top=10):
    # 1. Convert features to tensor with gradient tracking
    x_tensor = torch.FloatTensor(fc_features).unsqueeze(0).requires_grad_()
    
    # 2. Forward pass - get disease probability
    output = model(x_tensor)
    disease_prob = output[0, 1]  # Probability of Parkinson's
    
    # 3. Backward pass - compute gradients
    disease_prob.backward()
    
    # 4. Importance = gradient × feature_value (saliency)
    importance = (x_tensor.grad[0] * x_tensor[0]).detach().numpy()
    
    # 5. Get top 10 most influential connections
    top_indices = np.argsort(np.abs(importance))[-n_top:][::-1]
    
    # 6. Map to brain region names
    for idx in top_indices:
        roi_i, roi_j, i, j = self.get_connection_name(idx)
        results.append({
            'connection': f"{roi_i} ↔ {roi_j}",
            'fc_value': fc_features[idx],
            'importance': importance[idx],
            'in_literature': self._is_literature_validated(roi_i, roi_j)
        })
```

#### **B. Schizophrenia Explainer**
**File:** `src/inference/schizophrenia_explainer.py` (649 lines)

**Same architecture as Parkinson's:**
- 10 known literature patterns
- Gradient-based importance (top 10)
- Feature mapping for 6670 connections
- 2110 selected features (vs. 4114 for Parkinson's)

---

### **5. Response Structure** (`src/api/app.py`)

Explainer returns a dictionary that gets packaged into API response:

```python
# Line 575-585 in process_upload()
clinical_interp = {
    'detected_patterns': interpretation['detected_patterns'],  # Literature matches
    'risk_scores': interpretation['risk_scores'],              # {healthy: 0.X, disease: 0.Y}
    'total_patterns': interpretation['total_patterns_detected'],
    'summary': interpretation['clinical_summary'],
    'recommendation': interpretation['recommendation']
}

# NEW: Add gradient-based importance results
if 'model_evidence' in interpretation:
    clinical_interp['model_evidence'] = interpretation['model_evidence']
    # Structure:
    # {
    #   'top_features': [
    #     {
    #       'connection': 'Putamen_L ↔ Pallidum_L',
    #       'fc_value': 0.9925,
    #       'importance': -0.0019,
    #       'in_literature': True
    #     },
    #     ...
    #   ]
    # }
```

**Location:** `src/api/app.py` (lines 575-585)

---

### **6. Frontend Display** (`frontend/src/components/RiskReport.jsx`)

React component renders the explanation table:

```jsx
// Line 82-162
{modelEvidence && modelEvidence.top_features && (
  <div className="shap-analysis">
    <h3>🧠 Feature Importance Analysis</h3>
    <p>Gradient-based saliency: ∇(disease_prob) × FC_value</p>
    
    <table>
      <thead>
        <tr>
          <th>Brain Connection</th>
          <th>FC Value</th>           {/* Patient's connectivity */}
          <th>Importance</th>          {/* Gradient × value */}
          <th>Literature</th>          {/* Known pattern? */}
        </tr>
      </thead>
      <tbody>
        {modelEvidence.top_features.map((feature, idx) => (
          <tr key={idx}>
            <td>{feature.connection}</td>
            <td>{feature.fc_value.toFixed(4)}</td>
            <td style={{color: feature.importance > 0 ? 'red' : 'blue'}}>
              {feature.importance.toFixed(4)}
            </td>
            <td>{feature.in_literature ? '✓ Validated' : '○ Novel'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
)}
```

**Location:** `frontend/src/components/RiskReport.jsx` (lines 82-162)

---

## 📁 File Structure Assessment

### **Current Structure:**
```
src/
├── inference/                    # ✅ GOOD LOCATION
│   ├── __init__.py              # Exports: ParkinsonFCExplainer, SchizophreniaFCExplainer
│   ├── base_explainer.py        # Abstract base class
│   ├── parkinson_fc_explainer.py   # 606 lines - Parkinson's logic
│   └── schizophrenia_explainer.py  # 649 lines - Schizophrenia logic
├── api/
│   ├── app.py                   # FastAPI endpoints
│   └── task_registry.py         # Task configuration
├── models/
│   └── fc_mlp.py                # PyTorch model (for gradients)
└── preprocessing/
    └── aal_preprocessor.py      # Computes FC matrix

frontend/
└── src/
    └── components/
        └── RiskReport.jsx       # Display explanation table
```

### **Is Structure Change Needed? NO ✅**

**Reasoning:**
1. ✅ **Clear separation of concerns:**
   - `src/inference/` = Explanation logic (where it belongs)
   - `src/api/` = Orchestration & endpoints
   - `frontend/` = Visualization

2. ✅ **Modular design:**
   - Each explainer is self-contained (no external dependencies except atlas)
   - Easy to add new explainers (just inherit from `BaseExplainer`)

3. ✅ **Follows Python best practices:**
   - Package structure with `__init__.py`
   - Abstract base class for polymorphism
   - Task registry for configuration

4. ✅ **Industry-standard:**
   ```
   Similar to scikit-learn:
   - sklearn.linear_model (models)
   - sklearn.preprocessing (preprocessing)
   - sklearn.inspection (explainers) ← Our src/inference/
   ```

### **Only Improvement: Add Type Hints**

Current code could benefit from:
```python
# Example improvement in parkinson_fc_explainer.py
from typing import Dict, List, Tuple, Optional
import numpy.typing as npt

def interpret(
    self,
    fc_matrix: npt.NDArray[np.float64],
    fc_features: Optional[npt.NDArray[np.float64]] = None,
    model: Optional[torch.nn.Module] = None,
    use_shap: bool = False
) -> Dict[str, any]:
    """Type-safe interpretation method"""
    ...
```

But **not urgent** - current structure is solid.

---

## 🔗 Dependency Summary

```
Task Registry → App Loader → Explainer Instance → interpret() → API Response → Frontend
     ↓             ↓              ↓                    ↓            ↓           ↓
task_registry  app.py:137   parkinson_fc_   gradient_importance  app.py:580  RiskReport.jsx:82
   .py                      explainer.py:303                      

Key Data Flow:
1. User uploads fMRI → app.py saves to /tmp/uploads/
2. Background task extracts FC matrix (116x116) + features (2110 or 4114)
3. Model predicts disease probability
4. Explainer computes gradients (∇disease_prob)
5. Top 10 connections ranked by |gradient × FC_value|
6. Response includes model_evidence.top_features[]
7. Frontend maps to table rows
```

---

## ✅ Conclusion

**No structural changes needed.** The explanation feature is well-organized:

- ✅ Located in correct package (`src/inference/`)
- ✅ Proper abstraction (`BaseExplainer` → task-specific subclasses)
- ✅ Clean data flow (API → Explainer → Frontend)
- ✅ Easy to test (can unit test explainers in isolation)
- ✅ Follows industry patterns

**Next step:** Implement comprehensive test coverage (see test implementation plan).
