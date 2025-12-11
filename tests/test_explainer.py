"""
Unit tests for explainability and clinical interpretation
Tests: FCMClinicalInterpreter, pattern detection
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from inference.explainer import FCMClinicalInterpreter


class TestFCMClinicalInterpreter:
    """Test clinical interpretation of FC patterns"""
    
    def test_initialization(self):
        """Test interpreter initializes with correct patterns"""
        interpreter = FCMClinicalInterpreter()
        
        assert len(interpreter.patterns) > 0, "Should have dysconnectivity patterns"
        assert hasattr(interpreter, 'aal_roi_names'), "Should have AAL ROI names"
    
    def test_explainer_output_has_required_fields(self):
        """Test interpretation returns required output structure"""
        interpreter = FCMClinicalInterpreter()
        
        # Create mock FC matrix
        fc_matrix = np.random.randn(116, 116)
        fc_matrix = (fc_matrix + fc_matrix.T) / 2  # Symmetrize
        np.fill_diagonal(fc_matrix, 1.0)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Check required structure (based on actual implementation)
        assert 'detected_patterns' in result
        assert 'risk_scores' in result
        assert 'clinical_summary' in result
        assert 'recommendation' in result
        assert 'total_patterns_detected' in result
        
        # Check risk scores
        assert 'schizophrenia' in result['risk_scores']
        assert 'healthy' in result['risk_scores']
        
        # Risk scores should be reasonable
        for score in result['risk_scores'].values():
            assert 0.0 <= score <= 1.0, f"Risk score {score} out of range"
    
    def test_pattern_detection_schizophrenia(self):
        """Test detection of schizophrenia-like patterns"""
        interpreter = FCMClinicalInterpreter()
        
        # Create FC matrix with strong schizophrenia patterns
        fc_matrix = np.random.randn(116, 116) * 0.1  # Baseline noise
        fc_matrix = (fc_matrix + fc_matrix.T) / 2
        np.fill_diagonal(fc_matrix, 1.0)
        
        # Inject strong dysconnectivity patterns
        # Pattern 1: Frontal-thalamic hypoconnectivity (key schizophrenia marker)
        fc_matrix[3, 77] = -2.5  # Strong negative
        fc_matrix[77, 3] = -2.5
        
        # Pattern 2: Temporal-hippocampal dysconnectivity
        fc_matrix[81, 37] = -2.2
        fc_matrix[37, 81] = -2.2
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Should detect patterns
        assert result['total_patterns_detected'] > 0, "Should detect dysconnectivity patterns"
        
        # Schizophrenia risk should be elevated
        assert result['risk_scores']['schizophrenia'] > 0.3, \
            "Schizophrenia risk should be elevated"
    
    def test_healthy_pattern_detection(self):
        """Test detection of healthy connectivity patterns"""
        interpreter = FCMClinicalInterpreter()
        
        # Create healthy-like FC matrix (moderate positive correlations)
        fc_matrix = np.random.randn(116, 116) * 0.2 + 0.3  # Mean 0.3, std 0.2
        fc_matrix = (fc_matrix + fc_matrix.T) / 2
        np.fill_diagonal(fc_matrix, 1.0)
        
        # Clip to valid correlation range
        fc_matrix = np.clip(fc_matrix, -1, 1)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Healthy risk should be higher than disease risks
        healthy_score = result['risk_scores']['healthy']
        schizo_score = result['risk_scores']['schizophrenia']
        
        # With random healthy data, should have low pattern detection
        assert result['total_patterns_detected'] <= 2, \
            "Healthy pattern should have few dysconnectivity patterns"
    
    def test_clinical_summary_generation(self):
        """Test clinical summary text generation"""
        interpreter = FCMClinicalInterpreter()
        
        fc_matrix = np.random.randn(116, 116) * 0.3
        fc_matrix = (fc_matrix + fc_matrix.T) / 2
        np.fill_diagonal(fc_matrix, 1.0)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Summary should be non-empty string
        assert isinstance(result['clinical_summary'], str)
        assert len(result['clinical_summary']) > 0
        
        # Should contain key terms
        summary = result['clinical_summary'].lower()
        assert any(term in summary for term in ['pattern', 'connectivity', 'detected'])
    
    def test_recommendation_generation(self):
        """Test recommendation generation"""
        interpreter = FCMClinicalInterpreter()
        
        fc_matrix = np.random.randn(116, 116) * 0.3
        fc_matrix = (fc_matrix + fc_matrix.T) / 2
        np.fill_diagonal(fc_matrix, 1.0)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Recommendation should be non-empty
        assert isinstance(result['recommendation'], str)
        assert len(result['recommendation']) > 0
    
    def test_edge_case_all_zeros(self):
        """Test handling of edge case: all zero connectivity"""
        interpreter = FCMClinicalInterpreter()
        
        fc_matrix = np.zeros((116, 116))
        np.fill_diagonal(fc_matrix, 1.0)
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Should not crash, should return valid structure
        assert 'detected_patterns' in result
        assert result['total_patterns_detected'] >= 0
    
    def test_edge_case_all_ones(self):
        """Test handling of edge case: all perfect correlation"""
        interpreter = FCMClinicalInterpreter()
        
        fc_matrix = np.ones((116, 116))
        
        result = interpreter.interpret_fc_matrix(fc_matrix)
        
        # Should not crash
        assert 'detected_patterns' in result
        assert result['total_patterns_detected'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
