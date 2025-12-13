# Troubleshooting Guide

## 🐌 Slow Docker Build (20-35 minutes)

### Symptoms:
- `docker compose up -d --build` takes forever
- Stuck on "Installing PyTorch" step

### Root Cause:
PyTorch is a large package (~2GB). On slow CPUs or internet connections, installation takes 20-35 minutes.

### Solutions:

**Option 1: Use Pre-built Image (Fastest - 2 minutes)**
```bash
# Pull pre-built image from Docker Hub (coming soon)
docker pull yatinaz/schizo-biomarker-backend:latest
docker pull yatinaz/schizo-biomarker-frontend:latest
```

**Option 2: First Build Takes Long, But Cached After**
```bash
# First build: 20-35 minutes (one-time)
docker compose up -d --build

# Subsequent builds: <1 minute (cached)
docker compose up -d --build
```

**Option 3: Build Overnight**
```bash
# Start build and let it run overnight
nohup docker compose up -d --build > build.log 2>&1 &

# Check progress
tail -f build.log
```

**Option 4: Use Faster CPU**
- Build on a machine with 8+ CPU cores
- Copy the built images to slower machine:
```bash
# On fast machine:
docker save schizo-detect-biomarker-backend > backend.tar
docker save schizo-detect-biomarker-frontend > frontend.tar

# Transfer files to slow machine, then:
docker load < backend.tar
docker load < frontend.tar
docker compose up -d
```

---

## 🌐 Network Error During Build

### Symptoms:
```
ERROR: Could not download atlas
ERROR: Could not install torch
```

### Root Cause:
Docker needs internet access to:
1. Download PyTorch packages
2. Download AAL brain atlas (~50MB)

### Solutions:

**Check Internet Connection:**
```bash
# Test from within Docker
docker run --rm alpine ping -c 3 google.com
```

**If Behind Corporate Firewall:**
```bash
# Configure Docker proxy
# Edit ~/.docker/config.json:
{
  "proxies": {
    "default": {
      "httpProxy": "http://proxy.company.com:port",
      "httpsProxy": "http://proxy.company.com:port"
    }
  }
}
```

**Air-Gapped Environment:**
```bash
# Pre-download dependencies on a machine with internet:
pip download -r requirements.txt -d ./packages
docker save python:3.10-slim > python-base.tar

# Transfer to air-gapped machine and build offline
```

---

## 💾 Out of Memory During Analysis

### Symptoms:
```
Container killed (exit code 137)
Backend container restarts repeatedly
```

### Root Cause:
Each fMRI analysis uses 2-4GB RAM. Docker default is often 2GB.

### Solutions:

**Increase Docker Memory:**
- **Windows/Mac**: Docker Desktop → Settings → Resources → Memory: 8GB
- **Linux**: Docker uses all available RAM by default

**Check Current Memory:**
```bash
docker stats
```

**Restart with Memory Limit:**
```bash
docker compose down
docker compose up -d
```

---

## 🔴 Backend Won't Start

### Symptoms:
```
docker compose ps
# Shows: backend (unhealthy)
```

### Debug Steps:

**1. Check Logs:**
```bash
docker compose logs backend
```

**2. Common Errors:**

**Error: "No module named 'nilearn'"**
```bash
# Rebuild from scratch
docker compose down
docker compose build --no-cache backend
docker compose up -d
```

**Error: "Address already in use (port 8000)"**
```bash
# Kill process using port 8000
sudo lsof -ti:8000 | xargs kill -9
docker compose up -d
```

**Error: "Permission denied" (Windows/WSL2)**
```bash
# Fix file permissions
cd /path/to/project
chmod -R 755 .
docker compose up -d
```

---

## 📁 Upload Fails

### Symptoms:
- File upload button does nothing
- Console error: "413 Request Entity Too Large"

### Solutions:

**Check File Size:**
```bash
# Max file size: 1GB
ls -lh your-file.nii.gz
```

**Check nginx Config:**
```bash
docker compose exec frontend cat /etc/nginx/conf.d/default.conf | grep client_max_body_size
# Should show: client_max_body_size 1024M;
```

**If Still Fails:**
```bash
# Rebuild frontend
docker compose up -d --build frontend
```

---

## 🔍 Analysis Stuck at 0%

### Symptoms:
- Progress bar doesn't move
- Backend logs show no activity

### Debug:

**Check Backend Processing:**
```bash
docker compose logs -f backend
# Should show: "INFO:__main__:File uploaded..."
```

**Check Frontend Console:**
```bash
# Open browser DevTools (F12)
# Check Network tab for failed requests
```

**Manual API Test:**
```bash
# Test backend directly
curl -X POST http://localhost:8000/api/upload \
  -F "file=@test.nii.gz"

# Note the job_id, then check status:
curl http://localhost:8000/api/status/JOB_ID
```

---

## 🧹 Clean Up & Reset

### Full Reset (Deletes All Data):
```bash
# Stop containers
docker compose down

# Remove volumes (deletes uploaded files + cache)
docker compose down -v

# Remove images (forces rebuild)
docker rmi schizo-detect-biomarker-backend schizo-detect-biomarker-frontend

# Start fresh
docker compose up -d --build
```

### Keep Data, Rebuild Containers:
```bash
docker compose down
docker compose up -d --build
```

---

## 📊 Performance Monitoring

### Check Resource Usage:
```bash
# Real-time stats
docker stats

# Should show:
# CONTAINER    CPU %    MEM USAGE / LIMIT     MEM %
# backend      <50%     <4GB / 6GB            <67%
# frontend     <5%      <200MB / unlimited    N/A
```

### Check Disk Space:
```bash
# Docker takes a lot of space
docker system df

# Clean up unused images/containers
docker system prune -a
```

---

## 🆘 Still Having Issues?

1. **Check DEPLOYMENT_RISKS.md** - Known issues and limitations
2. **Check Docker Logs:**
   ```bash
   docker compose logs --tail=100
   ```
3. **Verify Prerequisites:**
   - Docker 20.10+
   - Docker Compose 2.0+
   - 8GB+ RAM
   - 20GB+ disk space
   - Internet connection (first build only)

4. **Test on Different Machine** - Could be hardware/OS-specific issue

5. **Open GitHub Issue** with:
   - Error logs (`docker compose logs`)
   - System info (`docker info`)
   - OS version
