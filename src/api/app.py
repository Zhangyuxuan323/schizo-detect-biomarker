"""
FastAPI Backend for fMRI Biomarker Detection System
Endpoints: upload, predict, status, results
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Optional
import uuid
import os
from pathlib import Path
import logging
import json
from datetime import datetime

# Import our modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data.preprocessing import AALPreprocessor, validate_bids_structure
from models.fc_mlp import FCMLPInference
from models.model_registry import ModelRegistry
from inference.explainer import FCMClinicalInterpreter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="fMRI Biomarker Detection API",
    description="Schizophrenia & Bipolar Disorder detection from fMRI functional connectivity",
    version="1.0.0"
)

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", 
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Global instances
UPLOAD_DIR = Path("uploads")
RESULTS_DIR = Path("results")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Initialize components
preprocessor = AALPreprocessor()
# Point to the central registry - use absolute path for Docker compatibility
# __file__ is /app/src/api/app.py, so go up to /app then into models/
app_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
registry_path = os.path.join(app_root, "models/registry.json")
model_registry = ModelRegistry(registry_path=registry_path)
explainer = FCMClinicalInterpreter()

# Load model
try:
    active_model_info = model_registry.get_model()
    model_path_str = active_model_info['model_path']
    
    # Resolve model path relative to app_root if it's relative
    if not os.path.isabs(model_path_str):
        model_path = os.path.join(app_root, model_path_str)
    else:
        model_path = model_path_str
    
    # Check if model exists, if not create placeholder
    if not Path(model_path).exists():
        logger.warning(f"Model not found at {model_path}. Using mock inference mode.")
        inference_engine = None
    else:
        logger.info(f"Loading model from: {model_path}")
        inference_engine = FCMLPInference(model_path)
        logger.info("✓ Model loaded successfully - REAL predictions enabled!")
except Exception as e:
    logger.warning(f"Could not load model: {e}. Using mock inference mode.")
    inference_engine = None

# Job status tracking
job_status = {}


class PredictionResponse(BaseModel):
    job_id: str
    status: str
    message: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    message: str
    result: Optional[Dict] = None


@app.get("/")
@app.get("/health")
async def root():
    """Health check endpoint"""
    return {
        "service": "fMRI Biomarker Detection API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": inference_engine is not None,
        "active_model": model_registry.registry.get('active_version', 'none')
    }


@app.post("/api/upload", response_model=PredictionResponse)
async def upload_fmri(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Upload raw fMRI BOLD data for preprocessing and prediction
    
    Args:
        file: NIfTI file (.nii or .nii.gz)
    
    Returns:
        Job ID for tracking
    """
    # Validate file format
    if not file.filename.endswith(('.nii', '.nii.gz')):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload NIfTI (.nii or .nii.gz) file."
        )
    
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    # Save uploaded file
    upload_path = UPLOAD_DIR / f"{job_id}_{file.filename}"
    
    try:
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"File uploaded: {upload_path} (Job ID: {job_id})")
        
        # Initialize job status
        job_status[job_id] = {
            'status': 'queued',
            'progress': 0.0,
            'message': 'File uploaded, queued for processing',
            'uploaded_at': datetime.now().isoformat(),
            'filename': file.filename
        }
        
        # Queue background processing
        background_tasks.add_task(process_fmri, job_id, str(upload_path))
        
        return PredictionResponse(
            job_id=job_id,
            status="queued",
            message="File uploaded successfully. Processing started."
        )
    
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.get("/api/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str):
    """
    Get processing status for a job
    
    Args:
        job_id: Job ID from upload
    
    Returns:
        Job status and results if complete
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    status_info = job_status[job_id]
    
    return JobStatus(
        job_id=job_id,
        status=status_info['status'],
        progress=status_info['progress'],
        message=status_info['message'],
        result=status_info.get('result', None)
    )


@app.get("/api/results/{job_id}")
async def get_results(job_id: str):
    """
    Get full results for completed job
    
    Args:
        job_id: Job ID
    
    Returns:
        Complete analysis results
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    if job_status[job_id]['status'] != 'completed':
        raise HTTPException(
            status_code=400,
            detail=f"Job not complete. Current status: {job_status[job_id]['status']}"
        )
    
    # Load results from file
    result_path = RESULTS_DIR / f"{job_id}_results.json"
    
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Results file not found")
    
    with open(result_path, 'r') as f:
        results = json.load(f)
    
    return results


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete job data and results
    
    Args:
        job_id: Job ID
    
    Returns:
        Deletion confirmation
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    # Delete uploaded file
    for file_path in UPLOAD_DIR.glob(f"{job_id}_*"):
        file_path.unlink()
    
    # Delete results
    result_path = RESULTS_DIR / f"{job_id}_results.json"
    if result_path.exists():
        result_path.unlink()
    
    # Remove from status
    del job_status[job_id]
    
    return {"message": "Job deleted successfully", "job_id": job_id}


async def process_fmri(job_id: str, file_path: str):
    """
    Background task: Preprocess fMRI and run inference
    
    Args:
        job_id: Job identifier
        file_path: Path to uploaded NIfTI file
    """
    try:
        # Update status: Preprocessing
        job_status[job_id].update({
            'status': 'preprocessing',
            'progress': 0.1,
            'message': 'Starting preprocessing...'
        })
        
        # Step 1: Validate file
        is_valid, validation_msg = validate_bids_structure(file_path)
        if not is_valid:
            raise ValueError(f"Invalid BIDS structure: {validation_msg}")
        
        job_status[job_id].update({
            'progress': 0.3,
            'message': 'Resampling to standard space...'
        })
        
        # Step 2: Preprocess with AAL atlas
        preproc_result = preprocessor.preprocess(file_path)
        fc_features = preproc_result['fc_features']
        fc_matrix = preproc_result['fc_matrix_full']
        
        job_status[job_id].update({
            'progress': 0.6,
            'message': 'Preprocessing complete, running ML inference...'
        })
        
        # Step 3: Model inference
        if inference_engine is not None:
            prediction = inference_engine.predict(fc_features)
        else:
            # Mock prediction for testing - match real model's binary output
            import numpy as np
            logger.warning("Using mock inference - no real model loaded")
            mock_probs = np.random.dirichlet([1, 1])  # Binary classification
            prediction = {
                'predicted_class': int(np.argmax(mock_probs)),
                'predicted_label': ['healthy', 'schizophrenia'][np.argmax(mock_probs)],
                'probabilities': {
                    'healthy': float(mock_probs[0]),
                    'schizophrenia': float(mock_probs[1])
                },
                'confidence': float(np.max(mock_probs))
            }
        
        job_status[job_id].update({
            'progress': 0.8,
            'message': 'Detecting literature-based FC patterns...'
        })
        
        # Step 4: Clinical interpretation
        interpretation = explainer.interpret_fc_matrix(fc_matrix)
        
        job_status[job_id].update({
            'progress': 0.95,
            'message': 'Compiling final results...'
        })
        
        # Step 5: Compile results
        results = {
            'job_id': job_id,
            'processed_at': datetime.now().isoformat(),
            'prediction': prediction,
            'clinical_interpretation': {
                'detected_patterns': interpretation['detected_patterns'],
                'risk_scores': interpretation['risk_scores'],
                'total_patterns': interpretation['total_patterns_detected'],
                'summary': interpretation['clinical_summary'],
                'recommendation': interpretation['recommendation']
            },
            'fc_matrix': fc_matrix.tolist(),  # For visualization
            'preprocessing_metadata': preproc_result['metadata']
        }
        
        # Save results to file
        result_path = RESULTS_DIR / f"{job_id}_results.json"
        with open(result_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Update final status
        job_status[job_id].update({
            'status': 'completed',
            'progress': 1.0,
            'message': 'Analysis complete',
            'result': {
                'predicted_label': prediction['predicted_label'],
                'confidence': prediction['confidence'],
                'risk_scores': interpretation['risk_scores'],
                'total_patterns_detected': interpretation['total_patterns_detected']
            }
        })
        
        logger.info(f"Job {job_id} completed successfully")
    
    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}")
        job_status[job_id].update({
            'status': 'failed',
            'progress': 0.0,
            'message': f'Processing failed: {str(e)}'
        })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
