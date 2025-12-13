#!/bin/bash
# Detailed Atlas Debugging - Run this IN the Docker container

echo "═══════════════════════════════════════════════════════"
echo "🔍 DETAILED ATLAS DEBUGGING (Inside Container)"
echo "═══════════════════════════════════════════════════════"
echo ""

echo "1️⃣  Checking /root/nilearn_data structure..."
find /root/nilearn_data -type f 2>/dev/null | sort
echo ""

echo "2️⃣  Checking file sizes..."
find /root/nilearn_data -type f -exec ls -lh {} \; 2>/dev/null | awk '{print $5, $9}'
echo ""

echo "3️⃣  Checking AAL.nii specifically..."
if [ -f "/root/nilearn_data/aal_SPM12/aal/atlas/AAL.nii" ]; then
    echo "✅ AAL.nii exists"
    ls -lh /root/nilearn_data/aal_SPM12/aal/atlas/AAL.nii
    echo "File type:"
    file /root/nilearn_data/aal_SPM12/aal/atlas/AAL.nii
    echo "MD5 checksum:"
    md5sum /root/nilearn_data/aal_SPM12/aal/atlas/AAL.nii
else
    echo "❌ AAL.nii MISSING!"
fi
echo ""

echo "4️⃣  Testing Python nilearn detection..."
python -c "
import os
import sys
sys.path.insert(0, '/app/src')

print('Python version:', sys.version)
print('Working directory:', os.getcwd())
print('')

# Check what nilearn sees
from nilearn import datasets
print('Checking if nilearn can find the atlas...')

# First, check directory structure
base_dir = '/root/nilearn_data/aal_SPM12'
print(f'Does {base_dir} exist?', os.path.exists(base_dir))
print(f'Contents of {base_dir}:', os.listdir(base_dir) if os.path.exists(base_dir) else 'N/A')

atlas_file = '/root/nilearn_data/aal_SPM12/aal/atlas/AAL.nii'
print(f'Does {atlas_file} exist?', os.path.exists(atlas_file))
if os.path.exists(atlas_file):
    print(f'File size: {os.path.getsize(atlas_file)} bytes')
    print(f'Readable:', os.access(atlas_file, os.R_OK))

print('')
print('Now trying to load with nilearn...')
try:
    # Try with explicit data_dir
    atlas = datasets.fetch_atlas_aal(version='SPM12', data_dir='/root/nilearn_data', verbose=2)
    print('✅ SUCCESS!')
    print('Atlas maps:', atlas.maps)
except Exception as e:
    print('❌ FAILED!')
    print('Error type:', type(e).__name__)
    print('Error:', str(e)[:500])
    import traceback
    traceback.print_exc()
"
echo ""

echo "═══════════════════════════════════════════════════════"
echo "📋 DETAILED DIAGNOSIS COMPLETE"
echo "═══════════════════════════════════════════════════════"
