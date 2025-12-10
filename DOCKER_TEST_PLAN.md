# Docker Deployment Test Plan

## Test Steps

### 1. Build (IN PROGRESS)
```bash
docker compose build
```
Expected: Both backend and frontend images built successfully

### 2. Start Services  
```bash
docker compose up -d
```
Expected: Both containers running

### 3. Check Status
```bash
docker compose ps
```
Expected:
- fmri-biomarker-backend: running, healthy
- fmri-biomarker-frontend: running, healthy

### 4. Check Logs
```bash
docker compose logs backend | head -20
docker compose logs frontend | head -20
```
Expected: No errors, model loaded

### 5. Test Backend API
```bash
curl http://localhost:8000/
```
Expected: JSON response with model_loaded: true

### 6. Test Frontend  
Open browser: http://localhost:3000
Expected: React app loads

### 7. Upload Test File
Upload: data/raw/ds004302/sub-19/func/sub-19_task-speech_bold.nii.gz
Expected: Processing completes, shows predictions

### 8. Verify Predictions
Expected:
- ML Model: ~91% Healthy
- Clinical Interpreter: ~80% Healthy  
- Both results displayed

### 9. Clean Up
```bash
docker compose down
docker compose down -v  # Remove volumes
```

## Success Criteria
✅ Build completes without errors
✅ Both services start and pass health checks
✅ API responds with model loaded
✅ Frontend loads in browser
✅ File upload and prediction works
✅ Both prediction systems show results
