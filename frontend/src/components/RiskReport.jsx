import React from 'react'

function RiskReport({ results }) {
  const { prediction, clinical_interpretation } = results
  
  // Determine risk level
  const getRiskLevel = () => {
    const maxProb = Math.max(
      prediction.probabilities.schizophrenia,
      prediction.probabilities.bipolar
    )
    
    if (maxProb > 0.7) return 'high'
    if (maxProb > 0.4) return 'medium'
    return 'low'
  }

  const riskLevel = getRiskLevel()

  return (
    <div className="results-section">
      <h2>Analysis Results</h2>

      {/* Approach 1: ML Model Prediction */}
      <div style={{ marginBottom: '40px' }}>
        <h3 style={{ 
          color: '#1976d2', 
          borderBottom: '2px solid #1976d2', 
          paddingBottom: '10px' 
        }}>
          🤖 Approach 1: Machine Learning Model
        </h3>
        <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
          Neural network trained on FC features (data-driven prediction)
        </p>
        
        <div className={`risk-card ${riskLevel}`} style={{ marginTop: '15px' }}>
          <h4>Prediction: {prediction.predicted_label.toUpperCase()}</h4>
          <p>Confidence: {(prediction.confidence * 100).toFixed(1)}%</p>
          
          <div style={{ marginTop: '15px' }}>
            <h5>Model Probabilities:</h5>
            <div style={{ display: 'flex', gap: '20px', marginTop: '10px' }}>
              <div>
                <strong>Schizophrenia:</strong>{' '}
                {(prediction.probabilities.schizophrenia * 100).toFixed(1)}%
              </div>
              <div>
                <strong>Bipolar:</strong>{' '}
                {(prediction.probabilities.bipolar * 100).toFixed(1)}%
              </div>
              <div>
                <strong>Healthy:</strong>{' '}
                {(prediction.probabilities.healthy * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Approach 2: Literature-Based Clinical Interpretation */}
      <div style={{ marginBottom: '40px' }}>
        <h3 style={{ 
          color: '#388e3c', 
          borderBottom: '2px solid #388e3c', 
          paddingBottom: '10px' 
        }}>
          📚 Approach 2: Literature-Based FC Pattern Analysis
        </h3>
        <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
          Rule-based analysis using 16 established FC dysconnectivity patterns from neuroscience literature
        </p>
        
        {/* Clinical Interpreter Risk Scores */}
        <div style={{ 
          padding: '20px', 
          background: '#e8f5e9', 
          borderRadius: '8px',
          marginTop: '15px',
          marginBottom: '20px'
        }}>
          <h5>Clinical Risk Assessment:</h5>
          <div style={{ display: 'flex', gap: '20px', marginTop: '10px' }}>
            <div>
              <strong>Schizophrenia Risk:</strong>{' '}
              {(clinical_interpretation.risk_scores.schizophrenia * 100).toFixed(0)}%
            </div>
            <div>
              <strong>Bipolar Risk:</strong>{' '}
              {(clinical_interpretation.risk_scores.bipolar * 100).toFixed(0)}%
            </div>
            <div>
              <strong>Healthy Profile:</strong>{' '}
              {(clinical_interpretation.risk_scores.healthy * 100).toFixed(0)}%
            </div>
          </div>
          <p style={{ fontSize: '12px', color: '#666', marginTop: '10px' }}>
            Based on {clinical_interpretation.total_patterns} detected dysconnectivity pattern(s)
          </p>
        </div>
        
        <div style={{ 
          padding: '20px', 
          background: '#f5f5f5', 
          borderRadius: '8px',
          marginBottom: '20px'
        }}>
          <h4>Summary</h4>
          <p style={{ whiteSpace: 'pre-line' }}>
            {clinical_interpretation.summary}
          </p>
        </div>

        <div style={{ 
          padding: '20px', 
          background: '#e3f2fd', 
          borderRadius: '8px',
          marginBottom: '20px'
        }}>
          <h4>Recommendation</h4>
          <p>{clinical_interpretation.recommendation}</p>
        </div>

        {/* Detected Patterns */}
        {clinical_interpretation.total_patterns > 0 && (
          <div>
            <h4>Detected FC Dysconnectivity Patterns ({clinical_interpretation.total_patterns})</h4>
            
            {/* Schizophrenia Patterns */}
            {clinical_interpretation.detected_patterns.schizophrenia.length > 0 && (
              <div className="pattern-list">
                <h5 style={{ color: '#d32f2f' }}>
                  Schizophrenia-Associated Patterns ({clinical_interpretation.detected_patterns.schizophrenia.length})
                </h5>
                {clinical_interpretation.detected_patterns.schizophrenia.map((pattern, idx) => (
                  <div key={idx} className="pattern-item">
                    <strong>{pattern.pattern_name}</strong>
                    <p>{pattern.clinical_relevance}</p>
                    <div style={{ fontSize: '14px', color: '#666' }}>
                      <div>ROI Pair: {pattern.roi_pair[0]} ↔ {pattern.roi_pair[1]}</div>
                      <div>Z-score: {pattern.z_score.toFixed(2)}</div>
                      <div>Reference: {pattern.reference}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Bipolar Patterns */}
            {clinical_interpretation.detected_patterns.bipolar.length > 0 && (
              <div className="pattern-list">
                <h5 style={{ color: '#f57c00' }}>
                  Bipolar Disorder-Associated Patterns ({clinical_interpretation.detected_patterns.bipolar.length})
                </h5>
                {clinical_interpretation.detected_patterns.bipolar.map((pattern, idx) => (
                  <div key={idx} className="pattern-item">
                    <strong>{pattern.pattern_name}</strong>
                    <p>{pattern.clinical_relevance}</p>
                    <div style={{ fontSize: '14px', color: '#666' }}>
                      <div>ROI Pair: {pattern.roi_pair[0]} ↔ {pattern.roi_pair[1]}</div>
                      <div>Z-score: {pattern.z_score.toFixed(2)}</div>
                      <div>Reference: {pattern.reference}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Shared Patterns */}
            {clinical_interpretation.detected_patterns.shared.length > 0 && (
              <div className="pattern-list">
                <h5 style={{ color: '#1976d2' }}>
                  Shared Patterns ({clinical_interpretation.detected_patterns.shared.length})
                </h5>
                {clinical_interpretation.detected_patterns.shared.map((pattern, idx) => (
                  <div key={idx} className="pattern-item">
                    <strong>{pattern.pattern_name}</strong>
                    <p>{pattern.clinical_relevance}</p>
                    <div style={{ fontSize: '14px', color: '#666' }}>
                      <div>ROI Pair: {pattern.roi_pair[0]} ↔ {pattern.roi_pair[1]}</div>
                      <div>Z-score: {pattern.z_score.toFixed(2)}</div>
                      <div>Reference: {pattern.reference}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Disclaimer */}
      <div style={{ 
        marginTop: '30px', 
        padding: '15px', 
        background: '#fff3e0',
        borderLeft: '4px solid #ff9800',
        borderRadius: '4px'
      }}>
        <strong>⚠️ Important Disclaimer:</strong>
        <p style={{ marginTop: '10px', fontSize: '14px' }}>
          This system is a research prototype and should NOT be used for clinical diagnosis. 
          All predictions and interpretations are based on experimental models trained on 
          limited data. Clinical evaluation by qualified healthcare professionals is required 
          for any psychiatric assessment.
        </p>
      </div>
    </div>
  )
}

export default RiskReport
