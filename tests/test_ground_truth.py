"""
Simplified working tests for our actual implementation
These tests verify the ground truth of our system
"""

import pytest
import numpy as np
import torch
import yaml
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data.preprocessing import AALPreprocessor, PreprocessingDetector
from models.fc_mlp import FCMLP, FCMLPInference
from inference.explainer import FCMClinicalInterpreter
from models.model_registry import ModelRegistry, create_preprocessing_config

# Skip tests that require network access in CI
skip_if_ci = pytest.mark.skipif(
    os.getenv('CI') == 'true',
    reason="Requires network access to download atlas (SSL issues in CI)"
)


class TestPreprocessingGroundTruth:
    """Ground truth tests for preprocessing"""
    
    @skip_if_ci
    def test_aal_has_116_rois(self):
        """GROUND TRUTH: AAL atlas must have exactly 116 ROIs"""
        preprocessor = AALPreprocessor()
        assert preprocessor.n_rois == 116, "AAL atlas MUST have 116 ROIs"
    
    @skip_if_ci
    def test_fc_features_dimension(self):
        """GROUND TRUTH: FC features must be 6670-dimensional (116*115/2)"""
        preprocessor = AALPreprocessor()
        timeseries = np.random.randn(100, 116)
        fc_features = preprocessor.compute_fc_matrix(timeseries)
        
        expected_dim = (116 * 115) // 2
        assert fc_features.shape == (expected_dim,), \
            f"FC features MUST be {expected_dim}-dimensional"
        assert expected_dim == 6670, "Sanity check: 116*115/2 = 6670"
    
    @skip_if_ci
    def test_fc_correlation_range(self):
        """GROUND TRUTH: Correlations must be in [-1, 1]"""
        preprocessor = AALPreprocessor()
        timeseries = np.random.randn(100, 116)
        fc_features = preprocessor.compute_fc_matrix(timeseries)
        
        assert np.all(fc_features >= -1.0), "Correlations must be >= -1"
        assert np.all(fc_features <= 1.0), "Correlations must be <= 1"
    
    @skip_if_ci
    def test_fc_matrix_symmetry(self):
        """GROUND TRUTH: FC matrix must be symmetric"""
        preprocessor = AALPreprocessor()
        timeseries = np.random.randn(100, 116)
        fc_features = preprocessor.compute_fc_matrix(timeseries)
        fc_matrix = preprocessor._features_to_matrix(fc_features)
        
        assert np.allclose(fc_matrix, fc_matrix.T), "FC matrix MUST be symmetric"
        assert np.allclose(np.diag(fc_matrix), 1.0), "Diagonal MUST be 1"


class TestModelGroundTruth:
    """Ground truth tests for model architecture"""
    
    def test_binary_classification(self):
        """GROUND TRUTH: System must do binary classification (2 classes)"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        mock_input = torch.randn(4, 6670)
        output = model(mock_input)
        
        assert output.shape == (4, 2), "Output MUST have 2 classes (binary)"
    
    def test_probability_sum_to_one(self):
        """GROUND TRUTH: Probabilities must sum to 1"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        mock_input = torch.randn(10, 6670)
        
        with torch.no_grad():
            probs = model.predict_proba(mock_input)
        
        prob_sums = probs.sum(dim=1)
        assert torch.allclose(prob_sums, torch.ones(10), atol=1e-5), \
            "Probabilities MUST sum to 1"
    
    def test_predictions_are_integers(self):
        """GROUND TRUTH: Predictions must be 0 or 1"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        mock_input = torch.randn(10, 6670)
        
        with torch.no_grad():
            predictions = model.predict(mock_input)
        
        assert torch.all((predictions == 0) | (predictions == 1)), \
            "Predictions MUST be 0 or 1"


class TestConfigGroundTruth:
    """Ground truth tests for configuration"""
    
    def test_config_binary_classification(self):
        """GROUND TRUTH: Config must specify 2 classes"""
        config_path = Path(__file__).parent.parent / 'configs' / 'model_config.yaml'
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Find n_classes in config (might be in different locations)
        n_classes = None
        if 'model' in config and 'n_classes' in config['model']:
            n_classes = config['model']['n_classes']
        elif 'architecture' in config and 'n_classes' in config['architecture']:
            n_classes = config['architecture']['n_classes']
        elif 'n_classes' in config:
            n_classes = config['n_classes']
        
        assert n_classes == 2, "Config MUST specify n_classes=2 (binary classification)"
    
    def test_config_input_dimension(self):
        """GROUND TRUTH: Config must specify input_dim=6670"""
        config_path = Path(__file__).parent.parent / 'configs' / 'model_config.yaml'
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Find input_dim
        input_dim = None
        if 'model' in config and 'input_dim' in config['model']:
            input_dim = config['model']['input_dim']
        elif 'architecture' in config and 'input_dim' in config['architecture']:
            input_dim = config['architecture']['input_dim']
        
        assert input_dim == 6670, "Config MUST specify input_dim=6670"
    
    def test_config_class_labels(self):
        """GROUND TRUTH: Config must have healthy and schizophrenia labels"""
        config_path = Path(__file__).parent.parent / 'configs' / 'model_config.yaml'
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Find class_labels
        class_labels = config.get('class_labels', {})
        
        assert 0 in class_labels, "Class 0 must be defined"
        assert 1 in class_labels, "Class 1 must be defined"
        assert class_labels[0] == 'healthy', "Class 0 MUST be 'healthy'"
        assert class_labels[1] == 'schizophrenia', "Class 1 MUST be 'schizophrenia'"


class TestIntegrationGroundTruth:
    """Ground truth tests for integration"""
    
    @skip_if_ci
    def test_preprocessing_to_model_pipeline(self):
        """GROUND TRUTH: Preprocessing output must feed directly into model"""
        # Preprocess
        preprocessor = AALPreprocessor()
        timeseries = np.random.randn(100, 116)
        fc_features = preprocessor.compute_fc_matrix(timeseries)
        
        # Model
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        # Convert to tensor and predict
        fc_tensor = torch.FloatTensor(fc_features).unsqueeze(0)
        
        with torch.no_grad():
            output = model(fc_tensor)
            probs = model.predict_proba(fc_tensor)
            prediction = model.predict(fc_tensor)
        
        # All should work without error
        assert output.shape == (1, 2)
        assert probs.shape == (1, 2)
        assert prediction.shape == (1,)
        assert prediction.item() in [0, 1]
    
    def test_model_save_and_load(self):
        """GROUND TRUTH: Model must be saveable and loadable"""
        import tempfile
        
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        # Get output before save
        torch.manual_seed(42)
        mock_input = torch.randn(2, 6670)
        
        model.eval()
        with torch.no_grad():
            output_before = model(mock_input)
        
        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pth"
            torch.save(model.state_dict(), model_path)
            
            model_loaded = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
            model_loaded.load_state_dict(torch.load(model_path))
            model_loaded.eval()
            
            with torch.no_grad():
                output_after = model_loaded(mock_input)
        
        assert torch.allclose(output_before, output_after), \
            "Loaded model MUST produce identical outputs"


class TestExplainerGroundTruth:
    """Ground truth tests for explainability"""
    
    def test_explainer_output_structure(self):
        """GROUND TRUTH: Explainer must return required fields"""
        interpreter = FCMClinicalInterpreter()
        
        fc_matrix = np.random.randn(116, 116)
        fc_matrix = (fc_matrix + fc_matrix.T) / 2
        np.fill_diagonal(fc_matrix, 1.0)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # These fields MUST exist
        required_fields = [
            'detected_patterns',
            'risk_scores', 
            'clinical_summary',
            'recommendation',
            'total_patterns_detected'
        ]
        
        for field in required_fields:
            assert field in result, f"Explainer MUST return '{field}'"
    
    def test_risk_scores_range(self):
        """GROUND TRUTH: Risk scores must be in [0, 1]"""
        interpreter = FCMClinicalInterpreter()
        
        fc_matrix = np.random.randn(116, 116) * 0.3
        fc_matrix = (fc_matrix + fc_matrix.T) / 2
        np.fill_diagonal(fc_matrix, 1.0)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        for disease, score in result['risk_scores'].items():
            assert 0.0 <= score <= 1.0, \
                f"Risk score for {disease} MUST be in [0, 1], got {score}"


class TestSystemInvariants:
    """Test system invariants that must always hold"""
    
    @skip_if_ci
    def test_fc_dimension_consistency(self):
        """INVARIANT: All components must agree on FC dimension"""
        preprocessor = AALPreprocessor()
        n_rois = preprocessor.n_rois
        
        expected_fc_dim = (n_rois * (n_rois - 1)) // 2
        
        # Model must accept this dimension
        model = FCMLP(input_dim=expected_fc_dim, hidden_dims=[512, 256], n_classes=2)
        
        # Test with actual data
        timeseries = np.random.randn(100, n_rois)
        fc_features = preprocessor.compute_fc_matrix(timeseries)
        
        assert fc_features.shape[0] == expected_fc_dim
        
        # Model must accept these features
        fc_tensor = torch.FloatTensor(fc_features).unsqueeze(0)
        model.eval()
        with torch.no_grad():
            output = model(fc_tensor)
        
        assert output.shape == (1, 2), "Pipeline dimensions MUST be consistent"
    
    @skip_if_ci
    def test_deterministic_preprocessing(self):
        """INVARIANT: Same input must produce same FC features"""
        preprocessor = AALPreprocessor()
        
        np.random.seed(42)
        timeseries1 = np.random.randn(100, 116)
        
        np.random.seed(42)
        timeseries2 = np.random.randn(100, 116)
        
        fc1 = preprocessor.compute_fc_matrix(timeseries1)
        fc2 = preprocessor.compute_fc_matrix(timeseries2)
        
        assert np.allclose(fc1, fc2), \
            "Same input MUST produce same FC features (deterministic)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
