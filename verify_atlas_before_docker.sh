#!/bin/bash
# Pre-Docker Atlas Verification
# Run this OUTSIDE Docker to verify atlas files before building

echo "═══════════════════════════════════════════════════════"
echo "🔍 PRE-DOCKER ATLAS VERIFICATION"
echo "═══════════════════════════════════════════════════════"
echo ""

echo "1️⃣  Checking atlas files exist..."
echo ""

check_file() {
    file=$1
    if [ -f "$file" ]; then
        echo "✅ $file"
        ls -lh "$file"
        echo "   MD5: $(md5sum $file | awk '{print $1}')"
    else
        echo "❌ MISSING: $file"
    fi
    echo ""
}

check_file "atlas_data/aal_SPM12/aal/atlas/AAL.nii"
check_file "atlas_data/aal_SPM12/aal/atlas/AAL.xml"
check_file "atlas_data/aal_SPM12/aal/ROI_MNI_V4.nii"
check_file "atlas_data/aal_SPM12/aal_for_SPM12.tar.gz"

echo "2️⃣  Testing if Python can load the atlas (without Docker)..."
python3 -c "
import sys
import os

# Test loading atlas with nilearn
try:
    from nilearn import datasets
    import tempfile
    import shutil
    
    # Copy atlas to a temp location to simulate Docker
    temp_dir = tempfile.mkdtemp()
    atlas_source = 'atlas_data/aal_SPM12'
    atlas_dest = os.path.join(temp_dir, 'aal_SPM12')
    
    print(f'Copying atlas to temp dir: {atlas_dest}')
    shutil.copytree(atlas_source, atlas_dest)
    
    print('Attempting to load atlas with nilearn...')
    atlas = datasets.fetch_atlas_aal(version='SPM12', data_dir=temp_dir, verbose=1)
    
    print('✅ SUCCESS!')
    print(f'Atlas loaded: {atlas.maps}')
    print(f'Number of labels: {len(atlas.labels)}')
    
    # Cleanup
    shutil.rmtree(temp_dir)
    
except Exception as e:
    print('❌ FAILED!')
    print(f'Error: {e}')
    import traceback
    traceback.print_exc()
" 2>&1

echo ""
echo "3️⃣  Checking git tracking..."
git ls-files atlas_data/ | grep "\.nii$"
echo ""

echo "═══════════════════════════════════════════════════════"
echo "📋 PRE-DOCKER VERIFICATION COMPLETE"
echo "═══════════════════════════════════════════════════════"
