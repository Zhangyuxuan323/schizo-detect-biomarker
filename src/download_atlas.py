"""
Helper script to pre-download AAL atlas with SSL workaround
Run this once to cache the atlas for future use
"""

import ssl
import urllib.request
from nilearn import datasets

print("Downloading AAL atlas (one-time setup)...")
print("This will be cached in ~/nilearn_data/")

# Workaround for SSL certificate issues
ssl._create_default_https_context = ssl._create_unverified_context

try:
    aal_atlas = datasets.fetch_atlas_aal(version='SPM12')
    print(f"\n✓ AAL atlas downloaded successfully!")
    print(f"  Location: {aal_atlas.maps}")
    print(f"  Number of ROIs: {len(aal_atlas.labels)}")
    print(f"\nAtlas is now cached. Future runs will use the cached version.")
except Exception as e:
    print(f"\n❌ Error downloading atlas: {e}")
    print("\nAlternative: Manually download from:")
    print("https://www.gin.cnrs.fr/AAL_files/aal_for_SPM12.tar.gz")
    print("Extract to: ~/nilearn_data/aal_SPM12/")
