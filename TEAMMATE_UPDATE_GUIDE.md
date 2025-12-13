# Update Guide - Atlas Network Dependency Fixed 🎉

## Critical Fix (Commit b02f006)

**The `AAL.nii` file was missing from git!** It was excluded by `.gitignore` (*.nii pattern).
This caused the atlas to be incomplete, forcing nilearn to download from the internet.

## What Was Wrong

The atlas download issue happened because:

1. **Dockerfile tried to bundle the atlas** in `/root/nilearn_data` ✅
2. **BUT** `AAL.nii` was excluded by `.gitignore` ❌
3. **Result**: Only `AAL.xml` was copied to Docker image (incomplete atlas)
4. **nilearn detected incomplete atlas** → tried to download → SSL error!

## The Fix (Commits 60c948c, 775edf4, b02f006)

### 1. Atlas Bundled in Image (60c948c)
- AAL atlas directory created in `atlas_data/aal_SPM12/`
- Copied into Docker image during build

### 2. Code Updated to Use Bundled Atlas (775edf4)
- `preprocessing.py` now checks for `/root/nilearn_data`
- Uses bundled atlas in Docker, falls back to default for local dev

### 3. **CRITICAL: Added Missing AAL.nii File (b02f006)** ⚡
- `AAL.nii` (1.8MB) was excluded by `.gitignore` (*.nii pattern)
- Force-added with `git add -f` to override gitignore
- **THIS WAS THE ROOT CAUSE** - without this file, atlas was incomplete!

## How to Update

```bash
# 1. Pull latest code
git pull origin main

# 2. Rebuild Docker images (this will include the bundled atlas)
docker-compose build

# 3. Start the application
docker-compose up

# That's it! No network needed during runtime ✅
```

## Verification

After rebuilding, you should see this in the logs:
```
INFO:data.preprocessing:Loading AAL atlas from bundled data...
INFO:data.preprocessing:AAL Preprocessor initialized with 116 ROIs
```

**NOT** this:
```
⚠ Processing failed: Could not load AAL atlas...
```

## What Changed

| File | Change |
|------|--------|
| `Dockerfile.backend` | Now copies bundled atlas instead of downloading |
| `atlas_data/aal_SPM12/` | **NEW** - Bundled atlas files (1.8MB) |
| `src/data/preprocessing.py` | Uses `data_dir='/root/nilearn_data'` parameter |
| `DEPLOYMENT_RISKS.md` | Updated Risk #2 - marked as FIXED |

## Benefits

✅ **No network required** during build OR runtime  
✅ **Works completely offline** after initial `docker-compose build`  
✅ **Only adds 1.8MB** to Docker image size  
✅ **Same code works** in Docker and local development  

## Troubleshooting

### Still seeing network errors?

1. **Make sure you rebuilt**: `docker-compose build --no-cache`
2. **Check atlas is in image**: 
   ```bash
   docker-compose run backend ls -lh /root/nilearn_data/aal_SPM12/aal/atlas/
   # Should show: AAL.nii (1.8MB)
   ```
3. **Check logs**: `docker-compose logs backend | grep atlas`
   - Should say "Loading AAL atlas from bundled data"
   - Should NOT say "Fetching AAL atlas" (old behavior)

### Old Docker images still around?

```bash
# Remove old images
docker images | grep schizo
docker rmi <old_image_id>

# Rebuild fresh
docker-compose build --no-cache
```

---

**Questions?** Check `TROUBLESHOOTING.md` or create an issue on GitHub.
