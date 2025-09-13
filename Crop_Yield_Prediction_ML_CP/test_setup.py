# test_setup.py
import sys
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")

# Test core libraries
try:
    import numpy as np
    import pandas as pd
    import sklearn
    print("✓ Core data science libraries installed")
except ImportError as e:
    print(f"✗ Missing: {e}")

try:
    import rasterio
    import geopandas as gpd
    print("✓ Geospatial libraries installed")
except ImportError as e:
    print(f"✗ Missing: {e}")

try:
    import sentinelhub
    print("✓ Satellite data libraries installed")
except ImportError as e:
    print(f"✗ Missing: {e}")
