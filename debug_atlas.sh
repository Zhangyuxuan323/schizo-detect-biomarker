#!/bin/bash
# Atlas Debugging Script
# Run this to diagnose why atlas isn't loading

echo "═══════════════════════════════════════════════════════"
echo "🔍 ATLAS DEBUGGING DIAGNOSTIC"
echo "═══════════════════════════════════════════════════════"
echo ""

echo "1️⃣  Checking Git status..."
git log --oneline -3
echo ""

echo "2️⃣  Checking Docker images..."
docker images | grep schizo
echo ""

echo "3️⃣  Checking if atlas exists in LOCAL repository..."
if [ -d "atlas_data/aal_SPM12" ]; then
    echo "✅ atlas_data/aal_SPM12 exists"
    ls -lh atlas_data/aal_SPM12/aal/atlas/ | head -5
else
    echo "❌ atlas_data/aal_SPM12 NOT FOUND - you need to git pull!"
fi
echo ""

echo "4️⃣  Checking if atlas exists in DOCKER IMAGE..."
docker-compose build backend >/dev/null 2>&1
docker run --rm schizo-detect-biomarker-backend ls -lh /root/nilearn_data/aal_SPM12/aal/atlas/ 2>&1 | grep -v "Docker container\|Fixing volume\|Permissions\|Not a git"
echo ""

echo "5️⃣  Checking if atlas exists in RUNNING CONTAINER..."
docker-compose up -d backend >/dev/null 2>&1
sleep 3
docker-compose exec backend ls -lh /root/nilearn_data/aal_SPM12/aal/atlas/ 2>&1
echo ""

echo "6️⃣  Checking what preprocessing.py does..."
docker-compose exec backend python -c "
import os
print('Does /root/nilearn_data exist?', os.path.exists('/root/nilearn_data'))
print('Does /root/nilearn_data/aal_SPM12 exist?', os.path.exists('/root/nilearn_data/aal_SPM12'))
print('Contents:', os.listdir('/root/nilearn_data') if os.path.exists('/root/nilearn_data') else 'DOES NOT EXIST')
" 2>&1
echo ""

echo "7️⃣  Testing AALPreprocessor initialization..."
docker-compose exec backend python -c "
import sys
sys.path.insert(0, '/app/src')
from data.preprocessing import AALPreprocessor
try:
    p = AALPreprocessor()
    print('✅ SUCCESS! Atlas path:', p.aal_atlas.maps)
except Exception as e:
    print('❌ FAILED:', str(e)[:300])
" 2>&1 | grep -v "Docker container\|Fixing volume\|Permissions\|Not a git"
echo ""

echo "8️⃣  Checking backend logs..."
docker-compose logs backend 2>&1 | grep -i "atlas\|error" | tail -10
echo ""

echo "═══════════════════════════════════════════════════════"
echo "📋 DIAGNOSIS COMPLETE"
echo "═══════════════════════════════════════════════════════"
echo ""
echo "Share this output if you need help debugging!"
