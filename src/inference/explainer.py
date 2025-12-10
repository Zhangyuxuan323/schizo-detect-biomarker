"""
Clinical Explainer: Literature-based FC Dysconnectivity Pattern Detector
Hardcoded rules from neuroscience literature - NO LLM
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FCPattern:
    """Represents a known functional connectivity pattern from literature"""
    name: str
    roi_pair: Tuple[str, str]
    roi_indices: Tuple[int, int]
    expected_change: str  # 'decreased', 'increased', 'variable'
    disorder: str  # 'schizophrenia', 'bipolar', 'both'
    reference: str
    clinical_relevance: str
    threshold_zscore: float = 2.0  # Z-score threshold for flagging


class FCMClinicalInterpreter:
    """
    Interpret functional connectivity patterns based on literature
    Checks ~20 well-established ROI pair dysconnectivities
    """
    
    def __init__(self):
        self.patterns = self._load_literature_patterns()
        self.aal_roi_names = self._get_aal_roi_map()
        logger.info(f"Loaded {len(self.patterns)} literature-based FC patterns")
    
    def _get_aal_roi_map(self) -> Dict[str, int]:
        """
        Map AAL ROI names to indices (0-115)
        Simplified mapping - full version would use nilearn atlas labels
        """
        # Key ROIs for psychiatric disorders (subset of 116)
        roi_map = {
            # Prefrontal regions
            'Frontal_Sup_L': 3, 'Frontal_Sup_R': 4,
            'Frontal_Mid_L': 7, 'Frontal_Mid_R': 8,
            'Frontal_Inf_Oper_L': 11, 'Frontal_Inf_Oper_R': 12,
            'Frontal_Inf_Tri_L': 13, 'Frontal_Inf_Tri_R': 14,
            
            # Temporal regions
            'Temporal_Sup_L': 81, 'Temporal_Sup_R': 82,
            'Temporal_Mid_L': 85, 'Temporal_Mid_R': 86,
            'Temporal_Inf_L': 89, 'Temporal_Inf_R': 90,
            
            # Thalamus
            'Thalamus_L': 77, 'Thalamus_R': 78,
            
            # Hippocampus
            'Hippocampus_L': 37, 'Hippocampus_R': 38,
            
            # Amygdala
            'Amygdala_L': 41, 'Amygdala_R': 42,
            
            # Cingulate (DMN components)
            'Cingulum_Ant_L': 31, 'Cingulum_Ant_R': 32,
            'Cingulum_Post_L': 35, 'Cingulum_Post_R': 36,
            
            # Precuneus (DMN)
            'Precuneus_L': 67, 'Precuneus_R': 68,
            
            # Parietal
            'Parietal_Sup_L': 59, 'Parietal_Sup_R': 60,
            'Parietal_Inf_L': 61, 'Parietal_Inf_R': 62,
            
            # Striatum
            'Caudate_L': 71, 'Caudate_R': 72,
            'Putamen_L': 73, 'Putamen_R': 74,
        }
        return roi_map
    
    def _load_literature_patterns(self) -> List[FCPattern]:
        """
        Hardcoded literature-based FC patterns
        Based on meta-analyses and systematic reviews
        """
        patterns = [
            # SCHIZOPHRENIA PATTERNS
            FCPattern(
                name="Frontal-Thalamic Hypoconnectivity",
                roi_pair=("Frontal_Sup_L", "Thalamus_L"),
                roi_indices=(3, 77),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Woodward et al. (2012) Biol Psychiatry",
                clinical_relevance="Associated with cognitive deficits and positive symptoms",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Temporal-Hippocampal Hyperconnectivity",
                roi_pair=("Temporal_Sup_L", "Hippocampus_L"),
                roi_indices=(81, 37),
                expected_change="increased",
                disorder="schizophrenia",
                reference="Benetti et al. (2009) Brain",
                clinical_relevance="Linked to auditory hallucinations",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Prefrontal-Parietal DMN Disruption",
                roi_pair=("Frontal_Mid_L", "Precuneus_L"),
                roi_indices=(7, 67),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Garrity et al. (2007) Am J Psychiatry",
                clinical_relevance="Default mode network dysfunction, self-referential thinking",
                threshold_zscore=1.8
            ),
            FCPattern(
                name="Frontal-Striatal Hypoconnectivity",
                roi_pair=("Frontal_Inf_Tri_L", "Caudate_L"),
                roi_indices=(13, 71),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Dandash et al. (2014) JAMA Psychiatry",
                clinical_relevance="Executive function and motor control deficits",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Anterior Cingulate-Thalamic Hypoconnectivity",
                roi_pair=("Cingulum_Ant_L", "Thalamus_L"),
                roi_indices=(31, 77),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Welsh et al. (2010) Schizophr Bull",
                clinical_relevance="Attention and error monitoring impairments",
                threshold_zscore=2.0
            ),
            
            # BIPOLAR DISORDER PATTERNS
            FCPattern(
                name="Amygdala-Prefrontal Hyperconnectivity",
                roi_pair=("Amygdala_L", "Frontal_Sup_L"),
                roi_indices=(41, 3),
                expected_change="increased",
                disorder="bipolar",
                reference="Strakowski et al. (2012) Mol Psychiatry",
                clinical_relevance="Emotional dysregulation and mood instability",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Frontal-Temporal Hyperconnectivity",
                roi_pair=("Frontal_Mid_L", "Temporal_Mid_L"),
                roi_indices=(7, 85),
                expected_change="increased",
                disorder="bipolar",
                reference="Vargas et al. (2013) JAMA Psychiatry",
                clinical_relevance="Manic episode prediction and emotional processing",
                threshold_zscore=1.8
            ),
            FCPattern(
                name="DMN Hyperconnectivity (Bipolar)",
                roi_pair=("Cingulum_Post_L", "Precuneus_L"),
                roi_indices=(35, 67),
                expected_change="increased",
                disorder="bipolar",
                reference="Öngür et al. (2010) Biol Psychiatry",
                clinical_relevance="Rumination and mood episode vulnerability",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Striatal-Thalamic Hyperconnectivity",
                roi_pair=("Putamen_L", "Thalamus_L"),
                roi_indices=(73, 77),
                expected_change="increased",
                disorder="bipolar",
                reference="Anticevic et al. (2014) JAMA Psychiatry",
                clinical_relevance="Reward processing abnormalities",
                threshold_zscore=2.0
            ),
            
            # SHARED PATTERNS (Both disorders)
            FCPattern(
                name="Temporal-Parietal Dysconnectivity",
                roi_pair=("Temporal_Sup_L", "Parietal_Inf_L"),
                roi_indices=(81, 61),
                expected_change="variable",
                disorder="both",
                reference="Sheffield & Barch (2016) Biol Psychiatry",
                clinical_relevance="Language and auditory processing deficits",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Frontal Interhemispheric Disconnection",
                roi_pair=("Frontal_Mid_L", "Frontal_Mid_R"),
                roi_indices=(7, 8),
                expected_change="decreased",
                disorder="both",
                reference="Zhou et al. (2015) Schizophr Res",
                clinical_relevance="Cognitive control and executive function",
                threshold_zscore=1.8
            ),
            FCPattern(
                name="Hippocampal-Amygdala Dysconnectivity",
                roi_pair=("Hippocampus_L", "Amygdala_L"),
                roi_indices=(37, 41),
                expected_change="variable",
                disorder="both",
                reference="Rigucci et al. (2010) Psychol Med",
                clinical_relevance="Memory encoding and emotional regulation",
                threshold_zscore=2.0
            ),
            
            # Additional high-impact connections
            FCPattern(
                name="Right Frontal-Thalamic Hypoconnectivity",
                roi_pair=("Frontal_Sup_R", "Thalamus_R"),
                roi_indices=(4, 78),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Woodward et al. (2012) Biol Psychiatry",
                clinical_relevance="Bilateral frontal-thalamic circuit dysfunction",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Temporal Interhemispheric Hyperconnectivity",
                roi_pair=("Temporal_Sup_L", "Temporal_Sup_R"),
                roi_indices=(81, 82),
                expected_change="increased",
                disorder="schizophrenia",
                reference="Hubl et al. (2004) Am J Psychiatry",
                clinical_relevance="Auditory verbal hallucinations",
                threshold_zscore=1.8
            ),
            FCPattern(
                name="Amygdala-Hippocampus Hyperconnectivity (Bipolar)",
                roi_pair=("Amygdala_R", "Hippocampus_R"),
                roi_indices=(42, 38),
                expected_change="increased",
                disorder="bipolar",
                reference="Yurgelun-Todd et al. (2000) Arch Gen Psychiatry",
                clinical_relevance="Emotional memory consolidation abnormalities",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Prefrontal-Striatal Hyperconnectivity (Bipolar)",
                roi_pair=("Frontal_Inf_Oper_L", "Putamen_L"),
                roi_indices=(11, 73),
                expected_change="increased",
                disorder="bipolar",
                reference="Marchand et al. (2012) J Affect Disord",
                clinical_relevance="Impulsivity and reward-seeking behavior",
                threshold_zscore=2.0
            ),
        ]
        
        return patterns
    
    def interpret_fc_matrix(self, 
                           fc_matrix: np.ndarray,
                           normative_mean: np.ndarray = None,
                           normative_std: np.ndarray = None) -> Dict:
        """
        Interpret FC matrix against literature-based patterns
        
        Args:
            fc_matrix: 116x116 FC matrix for patient
            normative_mean: Optional normative mean FC matrix (from healthy controls)
            normative_std: Optional normative std FC matrix
        
        Returns:
            Dict with detected patterns, risk scores, clinical suggestions
        """
        detected_patterns = {
            'schizophrenia': [],
            'bipolar': [],
            'shared': []
        }
        
        risk_scores = {
            'schizophrenia': 0.0,
            'bipolar': 0.0,
            'healthy': 0.0
        }
        
        # If normative data provided, compute z-scores
        if normative_mean is not None and normative_std is not None:
            fc_zscore = (fc_matrix - normative_mean) / (normative_std + 1e-8)
        else:
            # Fallback: use patient's own distribution for rough z-scoring
            fc_zscore = (fc_matrix - np.mean(fc_matrix)) / (np.std(fc_matrix) + 1e-8)
        
        # Check each literature pattern
        for pattern in self.patterns:
            i, j = pattern.roi_indices
            
            # Skip if indices out of bounds
            if i >= fc_matrix.shape[0] or j >= fc_matrix.shape[0]:
                continue
            
            obs_fc = fc_matrix[i, j]
            obs_zscore = fc_zscore[i, j]
            
            # Determine if pattern is present
            is_detected = False
            severity = abs(obs_zscore)
            
            if pattern.expected_change == "decreased":
                is_detected = obs_zscore < -pattern.threshold_zscore
            elif pattern.expected_change == "increased":
                is_detected = obs_zscore > pattern.threshold_zscore
            else:  # variable
                is_detected = abs(obs_zscore) > pattern.threshold_zscore
            
            if is_detected:
                detection = {
                    'pattern_name': pattern.name,
                    'roi_pair': pattern.roi_pair,
                    'observed_fc': float(obs_fc),
                    'z_score': float(obs_zscore),
                    'severity': float(severity),
                    'reference': pattern.reference,
                    'clinical_relevance': pattern.clinical_relevance
                }
                
                # Categorize by disorder
                if pattern.disorder == 'schizophrenia':
                    detected_patterns['schizophrenia'].append(detection)
                    risk_scores['schizophrenia'] += severity
                elif pattern.disorder == 'bipolar':
                    detected_patterns['bipolar'].append(detection)
                    risk_scores['bipolar'] += severity
                else:  # both
                    detected_patterns['shared'].append(detection)
                    risk_scores['schizophrenia'] += severity * 0.5
                    risk_scores['bipolar'] += severity * 0.5
        
        # Normalize risk scores
        total_patterns = sum(len(v) for v in detected_patterns.values())
        if total_patterns > 0:
            max_risk = max(risk_scores['schizophrenia'], risk_scores['bipolar'])
            if max_risk > 0:
                risk_scores['schizophrenia'] /= max_risk
                risk_scores['bipolar'] /= max_risk
                risk_scores['healthy'] = 1.0 - max(risk_scores['schizophrenia'], 
                                                    risk_scores['bipolar'])
                risk_scores['healthy'] = max(0.0, risk_scores['healthy'])
        else:
            # No patterns detected - likely healthy
            risk_scores['healthy'] = 0.8
            risk_scores['schizophrenia'] = 0.1
            risk_scores['bipolar'] = 0.1
        
        # Generate clinical summary
        summary = self._generate_clinical_summary(detected_patterns, risk_scores)
        
        return {
            'detected_patterns': detected_patterns,
            'risk_scores': risk_scores,
            'total_patterns_detected': total_patterns,
            'clinical_summary': summary,
            'recommendation': self._generate_recommendation(risk_scores)
        }
    
    def _generate_clinical_summary(self, 
                                   detected_patterns: Dict, 
                                   risk_scores: Dict) -> str:
        """Generate human-readable clinical summary"""
        total = sum(len(v) for v in detected_patterns.values())
        
        if total == 0:
            return "No significant FC dysconnectivity patterns detected. FC profile appears within normative range."
        
        summary_lines = [f"Detected {total} FC dysconnectivity pattern(s):"]
        
        if detected_patterns['schizophrenia']:
            summary_lines.append(
                f"\n- {len(detected_patterns['schizophrenia'])} schizophrenia-associated pattern(s):"
            )
            for p in detected_patterns['schizophrenia'][:3]:  # Top 3
                summary_lines.append(
                    f"  * {p['pattern_name']}: {p['clinical_relevance']}"
                )
        
        if detected_patterns['bipolar']:
            summary_lines.append(
                f"\n- {len(detected_patterns['bipolar'])} bipolar disorder-associated pattern(s):"
            )
            for p in detected_patterns['bipolar'][:3]:
                summary_lines.append(
                    f"  * {p['pattern_name']}: {p['clinical_relevance']}"
                )
        
        if detected_patterns['shared']:
            summary_lines.append(
                f"\n- {len(detected_patterns['shared'])} shared pattern(s) (both disorders)"
            )
        
        return "\n".join(summary_lines)
    
    def _generate_recommendation(self, risk_scores: Dict) -> str:
        """Generate clinical recommendation based on risk scores"""
        max_risk = max(risk_scores.values())
        
        if risk_scores['healthy'] == max_risk:
            return "FC profile suggests low psychiatric risk. No immediate clinical concerns."
        elif risk_scores['schizophrenia'] == max_risk:
            return "FC profile shows patterns consistent with schizophrenia-spectrum disorders. Clinical evaluation recommended."
        elif risk_scores['bipolar'] == max_risk:
            return "FC profile shows patterns consistent with bipolar disorder. Clinical evaluation recommended."
        else:
            return "Mixed FC patterns detected. Comprehensive psychiatric assessment recommended."


if __name__ == "__main__":
    # Test interpreter
    interpreter = FCMClinicalInterpreter()
    
    # Mock FC matrix (116x116)
    fc_matrix = np.random.randn(116, 116)
    fc_matrix = (fc_matrix + fc_matrix.T) / 2  # Symmetrize
    np.fill_diagonal(fc_matrix, 1.0)
    
    # Simulate some dysconnectivity
    fc_matrix[3, 77] = -0.5  # Frontal-Thalamic reduction
    fc_matrix[77, 3] = -0.5
    fc_matrix[81, 37] = 0.8  # Temporal-Hippocampal increase
    fc_matrix[37, 81] = 0.8
    
    result = interpreter.interpret_fc_matrix(fc_matrix)
    
    print("Clinical Interpretation Results:")
    print(f"Total patterns detected: {result['total_patterns_detected']}")
    print(f"Risk scores: {result['risk_scores']}")
    print(f"\n{result['clinical_summary']}")
    print(f"\nRecommendation: {result['recommendation']}")
