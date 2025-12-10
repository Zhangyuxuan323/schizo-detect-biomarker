"""
Basic tests for core functionality
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data.preprocessing import AALPreprocessor, PreprocessingDetector
from models.fc_mlp import FCMLP
from inference.explainer import FCMClinicalInterpreter


def test_aal_preprocessor_initialization():
    """Test AAL preprocessor can be initialized"""
    preprocessor = AALPreprocessor()
    assert preprocessor.n_rois == 116
    assert preprocessor.aal_atlas is not None


def test_fc_matrix_computation():
    """Test FC matrix computation from mock timeseries"""
    preprocessor = AALPreprocessor()
    
    # Mock ROI timeseries (100 timepoints, 116 ROIs)
    mock_timeseries = np.random.randn(100, 116)
    
    fc_features = preprocessor.compute_fc_matrix(mock_timeseries)
    
    # Should have 116*115/2 = 6670 features
    assert fc_features.shape == (6670,)
    
    # All correlations should be between -1 and 1
    assert np.all(fc_features >= -1.0)
    assert np.all(fc_features <= 1.0)


def test_fc_mlp_model():
    """Test FC-MLP forward pass"""
    model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=3)
    
    # Mock batch
    batch_size = 4
    mock_input = np.random.randn(batch_size, 6670).astype(np.float32)
    
    import torch
    mock_tensor = torch.FloatTensor(mock_input)
    
    # Forward pass
    output = model(mock_tensor)
    
    assert output.shape == (batch_size, 3)
    
    # Test prediction
    probs = model.predict_proba(mock_tensor)
    assert probs.shape == (batch_size, 3)
    
    # Probabilities should sum to 1
    assert np.allclose(probs.sum(dim=1).numpy(), 1.0)


def test_clinical_interpreter():
    """Test clinical pattern interpreter"""
    interpreter = FCMClinicalInterpreter()
    
    # Mock FC matrix
    fc_matrix = np.random.randn(116, 116)
    fc_matrix = (fc_matrix + fc_matrix.T) / 2  # Symmetrize
    np.fill_diagonal(fc_matrix, 1.0)
    
    # Interpret
    result = interpreter.interpret_fc_matrix(fc_matrix)
    
    assert 'detected_patterns' in result
    assert 'risk_scores' in result
    assert 'clinical_summary' in result
    assert 'recommendation' in result
    
    # Risk scores should sum to reasonable range
    risk_sum = sum(result['risk_scores'].values())
    assert 0.0 <= risk_sum <= 3.0


def test_preprocessing_detector():
    """Test preprocessing detection logic"""
    # This would require actual NIfTI files
    # Placeholder for now
    pass


def test_features_to_matrix_conversion():
    """Test FC features can be converted back to matrix"""
    preprocessor = AALPreprocessor()
    
    # Create mock features
    fc_features = np.random.randn(6670)
    
    # Convert to matrix
    fc_matrix = preprocessor._features_to_matrix(fc_features)
    
    assert fc_matrix.shape == (116, 116)
    
    # Should be symmetric
    assert np.allclose(fc_matrix, fc_matrix.T)
    
    # Diagonal should be 1
    assert np.allclose(np.diag(fc_matrix), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
