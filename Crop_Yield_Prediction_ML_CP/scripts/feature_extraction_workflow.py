# !/usr/bin/env python3
"""
Feature Extraction Workflow for Soil-Satellite Fusion Project
Creates synthetic satellite data and extracts spectral indices for machine learning
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS
import logging
from pathlib import Path
from datetime import datetime
import json

# Import custom modules
from config.config import *

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

class FeatureExtractor:
    """
    Feature extraction from satellite imagery for soil nutrient prediction
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.processed_dir = PROCESSED_DATA_DIR
        self.spectral_indices_dir = self.processed_dir / "spectral_indices"
        self.terrain_features_dir = self.processed_dir / "terrain_features"
        self.merged_features_dir = self.processed_dir / "merged_features"
        
    def create_synthetic_satellite_data(self, soil_samples_path: str) -> dict:
        """
        Create synthetic Sentinel-2 data based on soil sample locations
        This simulates the satellite data processing pipeline
        """
        print("Creating synthetic Sentinel-2 data...")
        
        # Read soil samples
        df = pd.read_csv(soil_samples_path)
        
        # Define bounding box around soil samples
        min_lat, max_lat = df['latitude'].min() - 0.01, df['latitude'].max() + 0.01
        min_lon, max_lon = df['longitude'].min() - 0.01, df['longitude'].max() + 0.01
        
        # Create synthetic imagery (100x100 pixels, 10m resolution)
        height, width = 100, 100
        transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
        
        # Simulate Sentinel-2 bands with realistic agricultural values
        np.random.seed(42)  # For reproducible results
        
        bands_data = {
            'B02_Blue': np.random.randint(800, 1500, (height, width)).astype(np.uint16),    # Blue
            'B03_Green': np.random.randint(900, 1800, (height, width)).astype(np.uint16),   # Green  
            'B04_Red': np.random.randint(600, 1400, (height, width)).astype(np.uint16),     # Red
            'B08_NIR': np.random.randint(2000, 4000, (height, width)).astype(np.uint16),   # NIR
            'B11_SWIR1': np.random.randint(1200, 2500, (height, width)).astype(np.uint16), # SWIR1
            'B12_SWIR2': np.random.randint(800, 2000, (height, width)).astype(np.uint16)   # SWIR2
        }
        
        # Add spatial patterns to make it more realistic
        y, x = np.ogrid[:height, :width]
        
        # Create gradients and patterns that correlate with agricultural features
        for band_name, band_data in bands_data.items():
            # Add spatial correlation
            spatial_pattern = np.sin(x/10) * np.cos(y/10) * 200
            bands_data[band_name] = np.clip(
                band_data + spatial_pattern.astype(np.int16), 
                0, 4095
            ).astype(np.uint16)
        
        # Save synthetic bands as GeoTIFF files
        satellite_dir = RAW_DATA_DIR / "satellite" / "synthetic_scenes"
        satellite_dir.mkdir(parents=True, exist_ok=True)
        
        band_files = {}
        
        for band_name, band_data in bands_data.items():
            output_path = satellite_dir / f"synthetic_{band_name}.tif"
            
            with rasterio.open(
                output_path, 'w',
                driver='GTiff',
                height=height, width=width,
                count=1, dtype=band_data.dtype,
                crs=CRS.from_epsg(4326),
                transform=transform
            ) as dst:
                dst.write(band_data, 1)
            
            band_files[band_name] = str(output_path)
            self.logger.info(f"Created synthetic band: {output_path}")
        
        # Save metadata
        metadata = {
            'scene_id': 'SYNTHETIC_S2A_MSIL2A_20250912T052641',
            'acquisition_date': '2025-09-12',
            'bounds': [min_lon, min_lat, max_lon, max_lat],
            'pixel_size': 10,  # meters
            'crs': 'EPSG:4326',
            'bands': band_files,
            'description': 'Synthetic Sentinel-2 data for soil-satellite fusion project'
        }
        
        metadata_path = satellite_dir / "scene_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Created synthetic satellite scene with {len(bands_data)} bands")
        return metadata
    
    def calculate_spectral_indices(self, scene_metadata: dict) -> pd.DataFrame:
        """
        Calculate spectral indices from satellite bands
        """
        print("Calculating spectral indices...")
        
        band_files = scene_metadata['bands']
        
        # Read bands
        with rasterio.open(band_files['B02_Blue']) as blue_src:
            blue = blue_src.read(1).astype(np.float32)
            profile = blue_src.profile
            transform = blue_src.transform
        
        with rasterio.open(band_files['B03_Green']) as green_src:
            green = green_src.read(1).astype(np.float32)
            
        with rasterio.open(band_files['B04_Red']) as red_src:
            red = red_src.read(1).astype(np.float32)
            
        with rasterio.open(band_files['B08_NIR']) as nir_src:
            nir = nir_src.read(1).astype(np.float32)
            
        with rasterio.open(band_files['B11_SWIR1']) as swir1_src:
            swir1 = swir1_src.read(1).astype(np.float32)
            
        with rasterio.open(band_files['B12_SWIR2']) as swir2_src:
            swir2 = swir2_src.read(1).astype(np.float32)
        
        # Calculate spectral indices
        indices = {}
        
        # NDVI (Normalized Difference Vegetation Index)
        indices['NDVI'] = (nir - red) / (nir + red + 1e-8)
        
        # SAVI (Soil Adjusted Vegetation Index) 
        L = 0.5  # soil brightness correction factor
        indices['SAVI'] = ((nir - red) / (nir + red + L)) * (1 + L)
        
        # NDWI (Normalized Difference Water Index)
        indices['NDWI'] = (green - nir) / (green + nir + 1e-8)
        
        # EVI (Enhanced Vegetation Index)
        indices['EVI'] = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)
        
        # GNDVI (Green Normalized Difference Vegetation Index)
        indices['GNDVI'] = (nir - green) / (nir + green + 1e-8)
        
        # SIPI (Structure Insensitive Pigment Index)
        indices['SIPI'] = (nir - blue) / (nir - red + 1e-8)
        
        # NDRE (Normalized Difference Red Edge) - using SWIR as proxy
        indices['NDRE'] = (nir - swir1) / (nir + swir1 + 1e-8)
        
        # MSI (Moisture Stress Index)
        indices['MSI'] = swir1 / nir
        
        # Save spectral indices as GeoTIFF files
        self.spectral_indices_dir.mkdir(parents=True, exist_ok=True)
        
        index_files = {}
        profile.update(dtype=rasterio.float32, count=1, nodata=-9999)
        
        for index_name, index_data in indices.items():
            output_path = self.spectral_indices_dir / f"{index_name}.tif"
            
            with rasterio.open(output_path, 'w', **profile) as dst:
                # Clip extreme values
                clipped_data = np.clip(index_data, -2, 2)
                dst.write(clipped_data, 1)
            
            index_files[index_name] = str(output_path)
            self.logger.info(f"Calculated spectral index: {index_name}")
        
        print(f"✓ Calculated {len(indices)} spectral indices")
        return index_files
    
    def create_terrain_features(self, scene_metadata: dict) -> dict:
        """
        Create synthetic terrain features (elevation, slope, aspect)
        """
        print("Creating terrain features...")
        
        bounds = scene_metadata['bounds']
        min_lon, min_lat, max_lon, max_lat = bounds
        
        height, width = 100, 100
        transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
        
        # Create synthetic elevation data (Maharashtra terrain: 200-400m elevation)
        np.random.seed(123)
        y, x = np.ogrid[:height, :width]
        
        # Base elevation with realistic terrain patterns
        base_elevation = 300 + 50 * np.sin(x/20) * np.cos(y/15)
        noise = np.random.normal(0, 10, (height, width))
        elevation = base_elevation + noise
        
        # Calculate slope (in degrees)
        dy, dx = np.gradient(elevation)
        slope = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))
        
        # Calculate aspect (in degrees)
        aspect = np.degrees(np.arctan2(-dx, dy))
        aspect = np.where(aspect < 0, aspect + 360, aspect)
        
        terrain_features = {
            'elevation': elevation.astype(np.float32),
            'slope': slope.astype(np.float32), 
            'aspect': aspect.astype(np.float32)
        }
        
        # Save terrain features
        self.terrain_features_dir.mkdir(parents=True, exist_ok=True)
        
        terrain_files = {}
        profile = {
            'driver': 'GTiff',
            'height': height, 'width': width,
            'count': 1, 'dtype': rasterio.float32,
            'crs': CRS.from_epsg(4326),
            'transform': transform,
            'nodata': -9999
        }
        
        for feature_name, feature_data in terrain_features.items():
            output_path = self.terrain_features_dir / f"{feature_name}.tif"
            
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(feature_data, 1)
            
            terrain_files[feature_name] = str(output_path)
            self.logger.info(f"Created terrain feature: {feature_name}")
        
        print(f"✓ Created {len(terrain_features)} terrain features")
        return terrain_files
    
    def extract_features_at_points(self, soil_samples_path: str, spectral_files: dict, terrain_files: dict) -> pd.DataFrame:
        """
        Extract feature values at soil sample locations
        """
        print("Extracting features at soil sample points...")
        
        # Read soil samples
        soil_df = pd.read_csv(soil_samples_path)
        
        # Create GeoDataFrame
        soil_gdf = gpd.GeoDataFrame(
            soil_df,
            geometry=gpd.points_from_xy(soil_df.longitude, soil_df.latitude),
            crs='EPSG:4326'
        )
        
        # Extract spectral indices
        all_files = {**spectral_files, **terrain_files}
        extracted_features = []
        
        for idx, point in soil_gdf.iterrows():
            point_features = {
                'sample_id': point['sample_id'],
                'latitude': point['latitude'],
                'longitude': point['longitude'],
                'N_ppm': point['N_ppm'],
                'P_ppm': point['P_ppm'], 
                'K_ppm': point['K_ppm'],
                'SOC_percent': point['SOC_percent'],
                'pH': point['pH']
            }
            
            # Extract values from raster files
            for feature_name, file_path in all_files.items():
                try:
                    with rasterio.open(file_path) as src:
                        # Sample raster at point location
                        coords = [(point.geometry.x, point.geometry.y)]
                        values = list(src.sample(coords))
                        point_features[feature_name] = values[0][0] if values[0] else np.nan
                        
                except Exception as e:
                    self.logger.warning(f"Could not extract {feature_name} for point {idx}: {e}")
                    point_features[feature_name] = np.nan
            
            extracted_features.append(point_features)
        
        # Create DataFrame with extracted features
        features_df = pd.DataFrame(extracted_features)
        
        # Save extracted features
        self.merged_features_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.merged_features_dir / "soil_satellite_features.csv"
        features_df.to_csv(output_path, index=False)
        
        print(f"✓ Extracted features for {len(features_df)} sample points")
        print(f"✓ Feature dataset saved: {output_path}")
        
        return features_df
    
    def create_feature_summary(self, features_df: pd.DataFrame) -> dict:
        """
        Create summary statistics of extracted features
        """
        # Identify feature columns (exclude soil nutrient columns)
        soil_columns = ['sample_id', 'latitude', 'longitude', 'N_ppm', 'P_ppm', 'K_ppm', 'SOC_percent', 'pH']
        feature_columns = [col for col in features_df.columns if col not in soil_columns]
        
        summary_stats = {}
        
        for col in feature_columns:
            if features_df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                summary_stats[col] = {
                    'mean': float(features_df[col].mean()),
                    'std': float(features_df[col].std()),
                    'min': float(features_df[col].min()),
                    'max': float(features_df[col].max()),
                    'count': int(features_df[col].count())
                }
        
        # Save summary
        summary_path = self.merged_features_dir / "feature_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_stats, f, indent=2)
        
        return summary_stats

def main():
    """Main feature extraction workflow"""
    
    print("=== Feature Extraction Workflow ===\n")
    
    extractor = FeatureExtractor()
    
    # Step 1: Create synthetic satellite data
    print("Step 1: Creating synthetic satellite data...")
    soil_samples_path = "data/raw/soil_samples/soil_sample_template.csv"
    
    scene_metadata = extractor.create_synthetic_satellite_data(soil_samples_path)
    
    # Step 2: Calculate spectral indices
    print("\nStep 2: Calculating spectral indices...")
    spectral_files = extractor.calculate_spectral_indices(scene_metadata)
    
    # Step 3: Create terrain features  
    print("\nStep 3: Creating terrain features...")
    terrain_files = extractor.create_terrain_features(scene_metadata)
    
    # Step 4: Extract features at soil sample points
    print("\nStep 4: Extracting features at sample points...")
    features_df = extractor.extract_features_at_points(
        soil_samples_path, 
        spectral_files, 
        terrain_files
    )
    
    # Step 5: Create feature summary
    print("\nStep 5: Creating feature summary...")
    summary_stats = extractor.create_feature_summary(features_df)
    
    # Display results
    print("\n=== Feature Extraction Complete! ===")
    print(f"\n📊 Dataset Summary:")
    print(f"  - Sample points: {len(features_df)}")
    print(f"  - Spectral indices: {len(spectral_files)}")
    print(f"  - Terrain features: {len(terrain_files)}")
    print(f"  - Total features: {len(spectral_files) + len(terrain_files)}")
    
    print(f"\n📁 Generated Files:")
    print(f"  - Spectral indices: data/processed/spectral_indices/")
    print(f"  - Terrain features: data/processed/terrain_features/")
    print(f"  - Combined dataset: data/processed/merged_features/soil_satellite_features.csv")
    print(f"  - Feature summary: data/processed/merged_features/feature_summary.json")
    
    # Display feature correlation preview
    feature_columns = [col for col in features_df.columns if col not in ['sample_id', 'latitude', 'longitude']]
    correlations = features_df[feature_columns].corr()
    
    print(f"\n🔗 Top Feature Correlations with Soil Properties:")
    soil_nutrients = ['N_ppm', 'P_ppm', 'K_ppm', 'SOC_percent', 'pH']
    
    for nutrient in soil_nutrients:
        if nutrient in correlations.columns:
            nutrient_corr = correlations[nutrient].abs().sort_values(ascending=False)
            top_features = nutrient_corr[1:4]  # Exclude self-correlation
            print(f"  {nutrient}:")
            for feature, corr_val in top_features.items():
                print(f"    - {feature}: {corr_val:.3f}")
    
    print(f"\n🚀 Next Step: Ready for Machine Learning Model Training!")
    print(f"    Run: python scripts/model_training_workflow.py")
    
    return features_df

if __name__ == "__main__":
    main()
