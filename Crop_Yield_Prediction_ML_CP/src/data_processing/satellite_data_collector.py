import os
import json
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import numpy as np

# Satellite data libraries
from sentinelsat import SentinelAPI, read_geojson, geojson_to_wkt
import requests
from config.config import *

class SatelliteDataCollector:
    """
    Sentinel-2 satellite data collection and management
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.satellite_dir = SATELLITE_DIR
        self.copernicus_user = COPERNICUS_USERNAME
        self.copernicus_pass = COPERNICUS_PASSWORD
        
        # Initialize Sentinel API
        if self.copernicus_user and self.copernicus_pass:
            try:
                # New Copernicus Data Space Ecosystem endpoint
                self.api = SentinelAPI(
                    self.copernicus_user,
                    self.copernicus_pass,
                    'https://dataspace.copernicus.eu/'  # New endpoint
                )
                self.logger.info("Connected to Copernicus Data Space Ecosystem")
            except Exception as e:
                self.logger.warning(f"Failed to connect to new endpoint, trying legacy: {e}")
                try:
                    # Fallback to legacy endpoint
                    self.api = SentinelAPI(
                        self.copernicus_user,
                        self.copernicus_pass,
                        'https://apihub.copernicus.eu/apihub'
                    )
                    self.logger.info("Connected to legacy Copernicus Hub")
                except Exception as e2:
                    self.logger.error(f"Failed to connect to Copernicus Hub: {e2}")
                    self.api = None
        else:
            self.logger.warning("Copernicus credentials not found in environment variables")
            self.api = None
    
    def create_aoi_from_soil_samples(self, soil_samples_path: str, buffer_km: float = 5.0) -> str:
        """
        Create Area of Interest (AOI) polygon from soil sample locations
        """
        try:
            # Read soil samples
            if soil_samples_path.endswith('.csv'):
                df = pd.read_csv(soil_samples_path)
                # Ensure coordinate columns are float type (fix for the encoding error)
                df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
                df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
                
                # Remove any rows with invalid coordinates
                df = df.dropna(subset=['latitude', 'longitude'])
                
                gdf = gpd.GeoDataFrame(
                    df, 
                    geometry=gpd.points_from_xy(df.longitude, df.latitude),
                    crs=CRS_WGS84
                )
            else:
                gdf = gpd.read_file(soil_samples_path)
            
            # Ensure we have valid data
            if len(gdf) == 0:
                raise ValueError("No valid soil sample coordinates found")
            
            # Create buffer around all sample points
            gdf_utm = gdf.to_crs(CRS_UTM)  # Convert to UTM for accurate buffering
            
            # Merge all points and create buffer
            merged_geometry = gdf_utm.geometry.unary_union
            buffered = merged_geometry.buffer(buffer_km * 1000)  # Convert km to meters
            
            # Convert back to WGS84 with clean data structure
            buffer_gdf = gpd.GeoDataFrame(
                {'id': [1], 'area_name': ['study_area']}, 
                geometry=[buffered], 
                crs=CRS_UTM
            )
            buffer_gdf = buffer_gdf.to_crs(CRS_WGS84)
            
            # Save AOI as GeoJSON
            aoi_path = self.satellite_dir / "study_area_aoi.geojson"
            # Ensure directory exists
            aoi_path.parent.mkdir(parents=True, exist_ok=True)
            
            buffer_gdf.to_file(aoi_path, driver='GeoJSON')
            
            self.logger.info(f"AOI created and saved: {aoi_path}")
            return str(aoi_path)
            
        except Exception as e:
            self.logger.error(f"Error creating AOI: {e}")
            raise e
    
    def search_sentinel2_products(
        self, 
        aoi_geojson: str,
        start_date: str = "2024-06-01",
        end_date: str = "2024-10-31",
        cloud_cover_max: int = 30,
        processing_level: str = "Level-2A"
    ) -> pd.DataFrame:
        """
        Search for Sentinel-2 products over the AOI
        """
        if not self.api:
            raise Exception("Copernicus API not initialized. Check credentials.")
        
        # Convert string dates to datetime objects (FIX FOR THE DATE ERROR)
        start_date_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_date_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        
        # Convert GeoJSON to WKT format
        footprint = geojson_to_wkt(read_geojson(aoi_geojson))
        
        # Query parameters with datetime objects
        query_params = {
            'footprint': footprint,
            'date': (start_date_dt, end_date_dt),  # Using datetime objects
            'platformname': 'Sentinel-2',
            'processinglevel': processing_level,
            'cloudcoverpercentage': (0, cloud_cover_max)
        }
        
        self.logger.info(f"Searching Sentinel-2 products from {start_date} to {end_date}")
        self.logger.info(f"Cloud cover threshold: {cloud_cover_max}%")
        
        try:
            products = self.api.query(**query_params)
            products_df = self.api.to_dataframe(products)
            
            if len(products_df) > 0:
                # Add useful columns
                products_df['download_size_gb'] = products_df['size'].str.extract(r'(\d+\.\d+)').astype(float)
                products_df['sensing_date'] = pd.to_datetime(products_df['beginposition'])
                products_df = products_df.sort_values('cloudcoverpercentage')
                
                # Save search results
                results_path = self.satellite_dir / f"sentinel2_search_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                products_df.to_csv(results_path)
                
                self.logger.info(f"Found {len(products_df)} Sentinel-2 products")
                self.logger.info(f"Search results saved: {results_path}")
                
                # Print summary
                print("\n=== Sentinel-2 Search Summary ===")
                print(f"Total products found: {len(products_df)}")
                print(f"Date range: {products_df['sensing_date'].min()} to {products_df['sensing_date'].max()}")
                print(f"Cloud cover range: {products_df['cloudcoverpercentage'].min():.1f}% - {products_df['cloudcoverpercentage'].max():.1f}%")
                print(f"Best 5 products (lowest cloud cover):")
                print(products_df[['title', 'sensing_date', 'cloudcoverpercentage', 'download_size_gb']].head())
                
            else:
                self.logger.warning("No Sentinel-2 products found for the specified criteria")
                
        except Exception as e:
            self.logger.error(f"Error searching for products: {e}")
            products_df = pd.DataFrame()
        
        return products_df
    
    def select_best_products(
        self, 
        products_df: pd.DataFrame, 
        max_products: int = 5,
        selection_criteria: str = 'cloud_cover'
    ) -> pd.DataFrame:
        """
        Select best products based on specified criteria
        """
        if len(products_df) == 0:
            return products_df
        
        if selection_criteria == 'cloud_cover':
            # Select products with lowest cloud cover
            selected = products_df.nsmallest(max_products, 'cloudcoverpercentage')
        elif selection_criteria == 'temporal':
            # Select products distributed across time period
            products_df_sorted = products_df.sort_values('sensing_date')
            indices = np.linspace(0, len(products_df_sorted)-1, min(max_products, len(products_df_sorted)), dtype=int)
            selected = products_df_sorted.iloc[indices]
        else:
            # Default: by cloud cover
            selected = products_df.nsmallest(max_products, 'cloudcoverpercentage')
        
        self.logger.info(f"Selected {len(selected)} products using {selection_criteria} criteria")
        
        # Save selection
        selection_path = self.satellite_dir / "selected_products.csv"
        selected.to_csv(selection_path)
        
        return selected
    
    def download_products(self, products_df: pd.DataFrame, max_concurrent: int = 2) -> List[str]:
        """
        Download selected Sentinel-2 products
        """
        if not self.api:
            raise Exception("Copernicus API not initialized")
        
        downloaded_files = []
        total_size_gb = products_df['download_size_gb'].sum()
        
        self.logger.info(f"Starting download of {len(products_df)} products ({total_size_gb:.2f} GB total)")
        
        # Create download directory
        download_dir = self.satellite_dir / "raw_scenes"
        download_dir.mkdir(exist_ok=True)
        
        for idx, (product_id, product) in enumerate(products_df.iterrows()):
            try:
                print(f"\n--- Downloading {idx+1}/{len(products_df)} ---")
                print(f"Product: {product['title']}")
                print(f"Date: {product['sensing_date']}")
                print(f"Cloud cover: {product['cloudcoverpercentage']:.1f}%")
                print(f"Size: {product['download_size_gb']:.2f} GB")
                
                # Download product
                download_info = self.api.download(product_id, directory_path=download_dir)
                downloaded_files.append(download_info['path'])
                
                self.logger.info(f"Successfully downloaded: {product['title']}")
                
            except Exception as e:
                self.logger.error(f"Failed to download {product['title']}: {e}")
                continue
        
        self.logger.info(f"Download completed. {len(downloaded_files)} products downloaded.")
        return downloaded_files
    
    def create_download_plan(self, products_df: pd.DataFrame) -> Dict:
        """
        Create a download plan with size and time estimates
        """
        if len(products_df) == 0:
            return {"status": "No products to download"}
        
        total_size_gb = products_df['download_size_gb'].sum()
        avg_download_speed_mbps = 10  # Assume 10 Mbps average speed
        estimated_time_hours = (total_size_gb * 1024 * 8) / (avg_download_speed_mbps * 60)  # Convert to hours
        
        plan = {
            "total_products": len(products_df),
            "total_size_gb": round(total_size_gb, 2),
            "estimated_download_time_hours": round(estimated_time_hours, 1),
            "recommended_batch_size": min(3, len(products_df)),
            "storage_required_gb": round(total_size_gb * 1.2, 2),  # 20% buffer for processing
            "products_summary": products_df[['title', 'sensing_date', 'cloudcoverpercentage', 'download_size_gb']].to_dict('records')
        }
        
        # Save plan
        plan_path = self.satellite_dir / "download_plan.json"
        with open(plan_path, 'w', encoding='utf-8') as f:
            json.dump(plan, f, indent=2, default=str)
        
        return plan


# Usage example
if __name__ == "__main__":
    collector = SatelliteDataCollector()
    
    # Example: Search for products
    aoi_path = "data/raw/satellite/study_area_aoi.geojson"  # You would create this first
    if Path(aoi_path).exists():
        products_df = collector.search_sentinel2_products(
            aoi_geojson=aoi_path,
            start_date="2024-06-01",
            end_date="2024-10-31",
            cloud_cover_max=20
        )
        
        if len(products_df) > 0:
            # Select best products
            selected = collector.select_best_products(products_df, max_products=3)
            
            # Create download plan
            plan = collector.create_download_plan(selected)
            print(f"\nDownload Plan: {plan}")
