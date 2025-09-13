import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path
from datetime import datetime, date
import json
from typing import Dict, List, Tuple
import logging
from config.config import *


class SoilDataCollector:
    """
    Soil sample data collection and validation for regional pooling strategy
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.soil_samples_dir = SOIL_SAMPLES_DIR
        
    def create_soil_sample_template(self, output_path: str = None) -> pd.DataFrame:
        """
        Create a standardized template for soil sample data collection
        Based on India's Soil Health Card format
        """
        if output_path is None:
            output_path = self.soil_samples_dir / "soil_sample_template.csv"
        
        # Template with sample data based on Indian soil conditions
        template_data = {
            'sample_id': [f'SMP_{i:04d}' for i in range(1, 6)],
            'village_name': ['Akola_Village', 'Washim_Village', 'Buldhana_Village', 'Yavatmal_Village', 'Nagpur_Village'],
            'district': ['Akola', 'Washim', 'Buldhana', 'Yavatmal', 'Nagpur'],
            'state': ['Maharashtra'] * 5,
            'latitude': [20.7002, 20.1123, 20.5307, 20.3897, 21.1458],  # Maharashtra coordinates
            'longitude': [77.0082, 77.1330, 76.1829, 78.1307, 79.0882],
            'elevation_m': [310, 290, 285, 320, 345],
            'collection_date': ['2025-01-15', '2025-01-16', '2025-01-17', '2025-01-18', '2025-01-19'],
            'collector_name': ['Field_Team_A', 'Field_Team_B', 'Field_Team_A', 'Field_Team_B', 'Field_Team_A'],
            
            # Soil nutrient data (based on typical Indian soil ranges)
            'N_ppm': [245.5, 198.2, 312.8, 156.3, 278.9],      # Nitrogen (typical range: 100-400 ppm)
            'P_ppm': [12.5, 18.2, 8.9, 22.1, 15.7],           # Phosphorus (typical range: 5-50 ppm)
            'K_ppm': [156.8, 134.2, 189.5, 142.1, 201.3],     # Potassium (typical range: 80-300 ppm)
            'SOC_percent': [0.65, 0.58, 0.72, 0.49, 0.83],    # Soil Organic Carbon (typical: 0.3-1.2%)
            'pH': [6.8, 7.2, 6.5, 7.8, 6.9],                 # pH (typical range: 5.5-8.5)
            
            # Additional parameters for better modeling
            'EC_dS_per_m': [0.35, 0.28, 0.42, 0.31, 0.38],   # Electrical Conductivity
            'S_ppm': [12.8, 18.5, 9.2, 15.7, 11.3],          # Sulfur
            'Zn_ppm': [0.8, 1.2, 0.6, 1.5, 0.9],             # Zinc
            'Fe_ppm': [4.2, 3.8, 5.1, 3.5, 4.7],             # Iron
            
            # Agricultural context
            'crop_grown': ['Wheat', 'Cotton', 'Soybean', 'Maize', 'Wheat'],
            'cropping_season': ['Rabi', 'Kharif', 'Kharif', 'Kharif', 'Rabi'],
            'soil_texture': ['Clay Loam', 'Sandy Loam', 'Clay', 'Loam', 'Sandy Clay Loam'],
            'irrigation_type': ['Canal', 'Borewell', 'Rainfed', 'Canal', 'Borewell'],
            'fertilizer_used': ['NPK', 'DAP+Urea', 'Complex', 'NPK', 'Organic'],
            
            # Quality control
            'sample_depth_cm': [15, 15, 15, 15, 15],           # Standard depth
            'sample_area_m2': [1000, 800, 1200, 900, 1100],   # Field area represented
            'gps_accuracy_m': [3, 3, 4, 3, 3],               # GPS accuracy
            'notes': ['Good field condition', 'Recently harvested', 'Near water source', 'Slope area', 'Flat terrain']
        }
        
        df = pd.DataFrame(template_data)
        
        # Save template
        df.to_csv(output_path, index=False)
        self.logger.info(f"Soil sample template created at: {output_path}")
        
        # Create instructions file
        self._create_sampling_instructions(output_path.parent / "sampling_instructions.md")
        
        return df
    
    def _create_sampling_instructions(self, output_path: Path):
        """Create detailed sampling instructions for field teams"""
        instructions = """
# Soil Sample Collection Instructions

## Regional Pooling Strategy
- Collect 8-12 samples per village
- Target 15-20 villages in the agro-ecological zone
- Total target: 200-250 samples for robust modeling

## GPS Coordinates Collection
- Use GPS device with <=3m accuracy
- Record coordinates in decimal degrees (WGS84)
- Take GPS reading at exact sampling location
- Record elevation if available

## Sampling Procedure
1. **Site Selection**: Choose representative areas avoiding boundaries, roads, water sources
2. **Sampling Pattern**: Use grid or random sampling within each field
3. **Depth**: Collect from 0-15cm depth (standard agricultural depth)
4. **Sample Size**: 500g minimum per sample
5. **Multiple Points**: Take 5-8 sub-samples in zigzag pattern, mix thoroughly

## Data Recording Requirements
- Sample ID (unique identifier)
- GPS coordinates (latitude, longitude)
- Collection date and time
- Collector name/team ID
- Field conditions and notes
- Crop information (current/previous)
- Visual soil assessment

## Laboratory Analysis Requirements
- N, P, K (available nutrients in ppm)
- SOC (Soil Organic Carbon in %)
- pH (soil reaction)
- EC (Electrical Conductivity)
- Secondary nutrients (S, Zn, Fe)

## Quality Control
- Ensure proper sample labeling
- Maintain cold chain if possible
- Submit to certified laboratory within 48 hours
- Keep duplicate samples for verification

## Data Validation Ranges
- N: 50-500 ppm (typical Indian soils)
- P: 2-60 ppm
- K: 50-400 ppm  
- SOC: 0.1-2.0%
- pH: 4.5-9.5
"""
        
        # Fix the encoding issue by specifying UTF-8
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(instructions)
    
    def validate_soil_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate soil sample data against expected ranges
        """
        validation_report = {
            'total_samples': len(df),
            'valid_samples': 0,
            'issues': []
        }
        
        # Check for required columns
        required_cols = ['sample_id', 'latitude', 'longitude', 'N_ppm', 'P_ppm', 'K_ppm', 'SOC_percent', 'pH']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            validation_report['issues'].append(f"Missing columns: {missing_cols}")
            return df, validation_report
        
        # Validate coordinate ranges (India bounds)
        lat_valid = (df['latitude'] >= 6.0) & (df['latitude'] <= 38.0)
        lon_valid = (df['longitude'] >= 68.0) & (df['longitude'] <= 98.0)
        coord_valid = lat_valid & lon_valid
        
        if not coord_valid.all():
            invalid_coords = df[~coord_valid]
            validation_report['issues'].append(f"Invalid coordinates: {len(invalid_coords)} samples")
        
        # Validate nutrient ranges
        nutrient_valid = pd.Series(True, index=df.index)
        
        for nutrient, (min_val, max_val) in NUTRIENT_RANGES.items():
            if nutrient in df.columns:
                valid_range = (df[nutrient] >= min_val) & (df[nutrient] <= max_val)
                invalid_count = (~valid_range).sum()
                if invalid_count > 0:
                    validation_report['issues'].append(f"{nutrient} out of range: {invalid_count} samples")
                nutrient_valid &= valid_range
        
        # Overall validity
        overall_valid = coord_valid & nutrient_valid
        validation_report['valid_samples'] = overall_valid.sum()
        
        # Flag problematic samples
        df['is_valid'] = overall_valid
        
        return df, validation_report
    
    def convert_to_geoformat(self, df: pd.DataFrame, output_path: str = None) -> gpd.GeoDataFrame:
        """
        Convert soil sample data to GeoDataFrame for spatial analysis
        """
        if output_path is None:
            output_path = self.soil_samples_dir / "soil_samples.geojson"
        
        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(
            df, 
            geometry=gpd.points_from_xy(df.longitude, df.latitude),
            crs=CRS_WGS84
        )
        
        # Save as GeoJSON
        gdf.to_file(output_path, driver='GeoJSON')
        self.logger.info(f"Soil samples saved as GeoJSON: {output_path}")
        
        return gdf


# Usage example
if __name__ == "__main__":
    collector = SoilDataCollector()
    
    # Create template
    template_df = collector.create_soil_sample_template()
    print("Soil sample template created successfully!")
    print(f"Template shape: {template_df.shape}")
    print(f"Columns: {list(template_df.columns)}")
