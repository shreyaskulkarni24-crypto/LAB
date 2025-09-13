# !/usr/bin/env python3
"""
Create enhanced dataset with sufficient samples for ML training
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from pathlib import Path

def create_enhanced_soil_dataset(num_samples=50):
    """Create enhanced soil dataset with realistic Indian values"""
    
    np.random.seed(42)  # Reproducible results
    
    print(f"Creating enhanced soil dataset with {num_samples} samples...")
    
    # Maharashtra districts
    districts = ['Akola', 'Washim', 'Buldhana', 'Yavatmal', 'Nagpur', 'Amravati', 'Wardha']
    
    data = {
        'sample_id': [f'SMP_{i:04d}' for i in range(1, num_samples + 1)],
        'village_name': [f'{np.random.choice(districts)}_V{i%10+1}' for i in range(num_samples)],
        'district': np.random.choice(districts, num_samples),
        'state': ['Maharashtra'] * num_samples,
        'latitude': np.round(np.random.uniform(19.5, 21.5, num_samples), 4),
        'longitude': np.round(np.random.uniform(76.0, 80.0, num_samples), 4),
        'elevation_m': np.random.randint(250, 450, num_samples),
        'collection_date': pd.date_range('2025-01-01', periods=num_samples, freq='3D').strftime('%Y-%m-%d'),
        'collector_name': [f'Team_{chr(65 + i%4)}' for i in range(num_samples)],
        
        # Realistic soil nutrient distributions for Maharashtra
        'N_ppm': np.clip(np.random.normal(280, 60, num_samples), 150, 450).round(1),
        'P_ppm': np.clip(np.random.lognormal(2.3, 0.5, num_samples), 8, 35).round(1),
        'K_ppm': np.clip(np.random.normal(180, 35, num_samples), 120, 280).round(1),
        'SOC_percent': np.clip(np.random.beta(3, 7, num_samples) * 1.2, 0.25, 0.85).round(2),
        'pH': np.clip(np.random.normal(7.1, 0.7, num_samples), 6.0, 8.2).round(1),
        
        # Additional nutrients
        'EC_dS_per_m': np.clip(np.random.gamma(2, 0.2, num_samples), 0.1, 1.0).round(2),
        'S_ppm': np.clip(np.random.exponential(10, num_samples), 5, 25).round(1),
        'Zn_ppm': np.clip(np.random.gamma(1.2, 0.6, num_samples), 0.3, 2.5).round(1),
        'Fe_ppm': np.clip(np.random.normal(14, 3, num_samples), 8, 22).round(1),
        
        # Context
        'crop_grown': np.random.choice(['Cotton', 'Soybean', 'Wheat', 'Maize', 'Sugarcane'], num_samples),
        'cropping_season': np.random.choice(['Kharif', 'Rabi'], num_samples, p=[0.7, 0.3]),
        'soil_texture': np.random.choice(['Vertisol', 'Black_Cotton', 'Red_Soil', 'Alluvial'], num_samples),
        'irrigation_type': np.random.choice(['Canal', 'Borewell', 'Drip', 'Rainfed'], num_samples),
        'fertilizer_used': np.random.choice(['NPK', 'DAP_Urea', 'Complex', 'Organic'], num_samples),
        
        'sample_depth_cm': np.full(num_samples, 15),
        'sample_area_m2': np.random.randint(800, 1200, num_samples),
        'gps_accuracy_m': np.random.choice([2, 3, 4], num_samples, p=[0.3, 0.5, 0.2]),
        'notes': [f'Field_sample_{i+1}' for i in range(num_samples)]
    }
    
    df = pd.DataFrame(data)
    
    # Save enhanced dataset
    output_path = Path("data/raw/soil_samples/enhanced_soil_samples.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Created enhanced dataset: {num_samples} samples")
    print(f"📁 Saved to: {output_path}")
    print(f"📊 Sample ranges:")
    print(f"  N: {df['N_ppm'].min():.1f} - {df['N_ppm'].max():.1f} ppm")
    print(f"  P: {df['P_ppm'].min():.1f} - {df['P_ppm'].max():.1f} ppm")
    print(f"  K: {df['K_ppm'].min():.1f} - {df['K_ppm'].max():.1f} ppm")
    print(f"  SOC: {df['SOC_percent'].min():.2f} - {df['SOC_percent'].max():.2f} %")
    print(f"  pH: {df['pH'].min():.1f} - {df['pH'].max():.1f}")
    
    return df

if __name__ == "__main__":
    create_enhanced_soil_dataset(50)
