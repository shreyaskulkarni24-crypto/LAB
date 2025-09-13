import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"

# Data subdirectories
SOIL_SAMPLES_DIR = RAW_DATA_DIR / "soil_samples"
SATELLITE_DIR = RAW_DATA_DIR / "satellite"
DEM_DIR = RAW_DATA_DIR / "dem"
FIELD_BOUNDARIES_DIR = RAW_DATA_DIR / "field_boundaries"

# Output directories
MAPS_DIR = OUTPUT_DIR / "maps"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

# API credentials
COPERNICUS_USERNAME = os.getenv('COPERNICUS_USERNAME')
COPERNICUS_PASSWORD = os.getenv('COPERNICUS_PASSWORD')
SENTINELHUB_CLIENT_ID = os.getenv('SENTINELHUB_CLIENT_ID')
SENTINELHUB_CLIENT_SECRET = os.getenv('SENTINELHUB_CLIENT_SECRET')

# Project settings
PROJECT_NAME = os.getenv('PROJECT_NAME', 'soil_satellite_fusion')
TARGET_REGION = os.getenv('TARGET_REGION', 'maharashtra')
STUDY_AREA_NAME = os.getenv('STUDY_AREA_NAME', 'sample_region')

# Model parameters
RANDOM_STATE = int(os.getenv('RANDOM_STATE', 42))
TEST_SIZE = float(os.getenv('TEST_SIZE', 0.3))
CV_FOLDS = int(os.getenv('CV_FOLDS', 5))

# Target nutrients for prediction
TARGET_NUTRIENTS = ['N', 'P', 'K', 'SOC', 'pH']

# Sentinel-2 bands of interest
SENTINEL2_BANDS = {
    'B02': 'Blue',
    'B03': 'Green', 
    'B04': 'Red',
    'B05': 'Red Edge 1',
    'B06': 'Red Edge 2',
    'B07': 'Red Edge 3',
    'B08': 'NIR',
    'B08A': 'Narrow NIR',
    'B11': 'SWIR1',
    'B12': 'SWIR2'
}

# Spectral indices to calculate
SPECTRAL_INDICES = [
    'NDVI',  # (B08 - B04) / (B08 + B04)
    'SAVI',  # ((B08 - B04) / (B08 + B04 + 0.5)) * 1.5
    'NDWI',  # (B03 - B08) / (B03 + B08)
    'EVI',   # Enhanced Vegetation Index
    'GNDVI', # (B08 - B03) / (B08 + B03)
    'SIPI'   # (B08 - B02) / (B08 - B04)
]

# Random Forest parameters
RF_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

# Coordinate reference systems
CRS_WGS84 = 'EPSG:4326'
CRS_UTM = 'EPSG:32643'  # UTM Zone 43N for India

# Data validation thresholds
NUTRIENT_RANGES = {
    'N': (0, 1000),     # ppm
    'P': (0, 200),      # ppm  
    'K': (0, 800),      # ppm
    'SOC': (0, 5),      # percentage
    'pH': (3, 10)       # pH scale
}
