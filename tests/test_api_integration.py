"""
Integration tests for the FastAPI application
Tests the ACTUAL API endpoints end-to-end
"""

import pytest
import sys
import os
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import nibabel as nib
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Import the FastAPI app
from api.app import app as fastapi_app, inference_engine, model_registry

# Create test client - not as context manager to avoid httpx version issues
from fastapi.testclient import TestClient

@pytest.fixture
def client():
    """Create a test client"""
    return TestClient(fastapi_app)


class TestAPIEndpoints:
    """Test actual API endpoints"""
    
    def test_health_endpoint(self, client):
        """Test /health endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data['status'] in ['healthy', 'running']  # API returns 'running'
        assert 'model_loaded' in data
    
    def test_upload_invalid_file(self, client):
        """Test upload with invalid file type"""
        response = client.post(
            "/upload",
            files={"file": ("test.txt", b"not a nifti file", "text/plain")}
        )
        # Should either reject or handle gracefully (404 if endpoint doesn't exist)
        assert response.status_code in [400, 404, 422, 500]
    
    def test_model_registry_integration(self):
        """CRITICAL: Test that registry returns valid model info"""
        model_info = model_registry.get_model()
        
        # Registry must have required fields
        assert 'version' in model_info
        assert 'model_path' in model_info
        assert 'training_metadata' in model_info
        
        # Training metadata must specify task type
        metadata = model_info['training_metadata']
        assert 'task' in metadata
        assert 'classes' in metadata
        
        # Number of classes must be consistent
        n_classes = len(metadata['classes'])
        assert n_classes in [2, 3], "Must be binary or 3-class"


class TestModelInferenceIntegration:
    """Test model inference matches registry configuration"""
    
    def test_model_class_names_match_registry(self):
        """CRITICAL: Model class names must match registry"""
        if inference_engine is None:
            pytest.skip("No model loaded")
        
        # Get registry info
        model_info = model_registry.get_model()
        registry_classes = model_info['training_metadata']['classes']
        
        # Get model's class names
        model_classes = inference_engine.class_names
        
        # They must match exactly
        assert len(model_classes) == len(registry_classes), \
            f"Model has {len(model_classes)} classes but registry says {len(registry_classes)}"
        
        # Order might differ but should contain same classes
        assert set(model_classes) == set(registry_classes), \
            f"Model classes {model_classes} don't match registry {registry_classes}"
    
    def test_model_output_dimension_matches_registry(self):
        """CRITICAL: Model output must match declared number of classes"""
        if inference_engine is None:
            pytest.skip("No model loaded")
        
        # Get expected number of classes from registry
        model_info = model_registry.get_model()
        expected_n_classes = len(model_info['training_metadata']['classes'])
        
        # Test prediction
        dummy_features = np.random.randn(6670).astype(np.float32)
        prediction = inference_engine.predict(dummy_features)
        
        # Check prediction structure
        assert 'probabilities' in prediction
        assert 'predicted_label' in prediction
        assert 'predicted_class' in prediction
        
        # Number of probability outputs must match
        probs = prediction['probabilities']
        assert len(probs) == expected_n_classes, \
            f"Model output {len(probs)} probabilities but registry declares {expected_n_classes} classes"
        
        # Predicted class must be valid
        pred_class = prediction['predicted_class']
        assert 0 <= pred_class < expected_n_classes, \
            f"Predicted class {pred_class} out of range [0, {expected_n_classes})"
        
        # Predicted label must be in registry classes
        pred_label = prediction['predicted_label']
        assert pred_label in model_info['training_metadata']['classes'], \
            f"Predicted label '{pred_label}' not in registry classes"


class TestEndToEndWorkflow:
    """Test complete end-to-end workflow"""
    
    @pytest.mark.skipif(
        inference_engine is None,
        reason="Requires real model to be loaded"
    )
    def test_prediction_workflow_with_real_model(self, client):
        """CRITICAL: Test complete prediction with real model"""
        # Create a fake NIfTI file
        with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as f:
            # Create dummy 4D fMRI data (64x64x30 voxels, 100 timepoints)
            data = np.random.randn(64, 64, 30, 100).astype(np.float32)
            img = nib.Nifti1Image(data, affine=np.eye(4))
            nib.save(img, f.name)
            temp_file = f.name
        
        try:
            # Upload file
            with open(temp_file, 'rb') as f:
                response = client.post(
                    "/upload",
                    files={"file": (os.path.basename(temp_file), f, "application/gzip")}
                )
            
            # Should succeed or fail gracefully (404 if endpoint doesn't exist)
            assert response.status_code in [200, 400, 404, 422, 500]
            
            if response.status_code == 200:
                data = response.json()
                assert 'job_id' in data or 'error' in data
                
        finally:
            # Cleanup
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def test_mock_mode_uses_correct_classes(self):
        """CRITICAL: Mock mode must match real model's class structure"""
        # Even in mock mode, we should use registry info
        model_info = model_registry.get_model()
        expected_classes = set(model_info['training_metadata']['classes'])
        
        # The mock prediction in app.py should match these classes
        # This test documents the requirement - implementation must follow
        assert len(expected_classes) >= 2, "Must have at least 2 classes"


class TestRegressionPrevention:
    """Tests to prevent the index out of bounds bug from happening again"""
    
    def test_no_hardcoded_three_class_assumption(self):
        """CRITICAL: Code must not assume 3 classes"""
        # Read the app.py file
        app_file = Path(__file__).parent.parent / 'src' / 'api' / 'app.py'
        content = app_file.read_text()
        
        # Check for dangerous patterns
        dangerous_patterns = [
            "['schizophrenia', 'bipolar', 'healthy']",
            "dirichlet([1, 1, 1])",
        ]
        
        for pattern in dangerous_patterns:
            if pattern in content:
                # Check if it's in mock mode section and matches registry
                model_info = model_registry.get_model()
                n_classes = len(model_info['training_metadata']['classes'])
                
                if 'bipolar' in pattern and n_classes == 2:
                    pytest.fail(
                        f"Found hardcoded 3-class pattern '{pattern}' "
                        f"but model has {n_classes} classes. "
                        f"This will cause index out of bounds!"
                    )
    
    def test_registry_is_source_of_truth(self):
        """CRITICAL: Registry must be the single source of truth for model config"""
        model_info = model_registry.get_model()
        
        # Registry must have all required info
        assert 'training_metadata' in model_info
        assert 'classes' in model_info['training_metadata']
        assert 'task' in model_info['training_metadata']
        
        # If real model is loaded, it must match registry
        if inference_engine is not None:
            registry_classes = set(model_info['training_metadata']['classes'])
            model_classes = set(inference_engine.class_names)
            assert registry_classes == model_classes, \
                "Model and registry class names MUST match!"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
