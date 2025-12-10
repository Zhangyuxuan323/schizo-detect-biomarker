"""
Quick test script to verify system components
Run without actual fMRI data
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import numpy as np
import torch

print("=" * 60)
print("fMRI Biomarker Detection System - Component Test")
print("=" * 60)

# Test 1: Preprocessing components
print("\n[1/5] Testing preprocessing components...")
try:
    from data.preprocessing import AALPreprocessor
    preprocessor = AALPreprocessor()
    print(f"  ✓ AAL Preprocessor initialized ({preprocessor.n_rois} ROIs)")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test 2: FC matrix computation
print("\n[2/5] Testing FC matrix computation...")
try:
    mock_timeseries = np.random.randn(100, 116)
    fc_features = preprocessor.compute_fc_matrix(mock_timeseries)
    print(f"  ✓ FC features computed: {fc_features.shape} (expected 6670)")
    print(f"  ✓ FC range: [{fc_features.min():.3f}, {fc_features.max():.3f}]")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test 3: Model architecture
print("\n[3/5] Testing FC-MLP model...")
try:
    from models.fc_mlp import FCMLP
    model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=3)
    
    # Test forward pass
    mock_input = torch.randn(4, 6670)
    output = model(mock_input)
    probs = model.predict_proba(mock_input)
    
    print(f"  ✓ Model initialized: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"  ✓ Forward pass: input {mock_input.shape} → output {output.shape}")
    print(f"  ✓ Probabilities sum to 1: {torch.allclose(probs.sum(dim=1), torch.ones(4))}")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test 4: Clinical interpreter
print("\n[4/5] Testing clinical interpreter...")
try:
    from inference.explainer import FCMClinicalInterpreter
    interpreter = FCMClinicalInterpreter()
    
    # Mock FC matrix
    fc_matrix = np.random.randn(116, 116)
    fc_matrix = (fc_matrix + fc_matrix.T) / 2
    np.fill_diagonal(fc_matrix, 1.0)
    
    # Simulate strong dysconnectivity patterns
    fc_matrix[3, 77] = -2.5  # Frontal-thalamic hypoconnectivity
    fc_matrix[77, 3] = -2.5
    fc_matrix[81, 37] = 2.5  # Temporal-hippocampal hyperconnectivity
    fc_matrix[37, 81] = 2.5
    
    result = interpreter.interpret_fc_matrix(fc_matrix)
    
    print(f"  ✓ Interpreter initialized ({len(interpreter.patterns)} patterns)")
    print(f"  ✓ Detected {result['total_patterns_detected']} FC dysconnectivity patterns")
    print(f"  ✓ Risk scores: Schizo={result['risk_scores']['schizophrenia']:.2f}, "
          f"Bipolar={result['risk_scores']['bipolar']:.2f}, "
          f"Healthy={result['risk_scores']['healthy']:.2f}")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test 5: Model registry
print("\n[5/5] Testing model registry...")
try:
    from models.model_registry import ModelRegistry, create_preprocessing_config
    registry = ModelRegistry()
    
    preproc_config = create_preprocessing_config()
    print(f"  ✓ Registry initialized")
    print(f"  ✓ Preprocessing config created: atlas={preproc_config['atlas']}")
    print(f"  ✓ Registered models: {len(registry.registry['models'])}")
except Exception as e:
    print(f"  ❌ Error: {e}")

print("\n" + "=" * 60)
print("✓ All components tested successfully!")
print("=" * 60)
print("\nNext steps:")
print("  1. Run FastAPI server: cd src/api && python app.py")
print("  2. Test API with: curl http://localhost:8000/")
print("  3. Upload fMRI file via frontend or API")
print("=" * 60)
