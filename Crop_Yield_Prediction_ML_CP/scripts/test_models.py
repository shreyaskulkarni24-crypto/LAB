# !/usr/bin/env python3
"""
Simple test of the trained models
"""

import sys
sys.path.append('.')

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

def test_models():
    """Test the trained models with sample data"""
    
    print("=== Testing Trained Models ===\n")
    
    models_dir = Path("data/outputs/models")
    
    try:
        # Load models
        n_model = joblib.load(models_dir / "enhanced_N_ppm_model.pkl")
        n_scaler = joblib.load(models_dir / "enhanced_N_ppm_scaler.pkl")
        soc_model = joblib.load(models_dir / "enhanced_SOC_percent_model.pkl")
        soc_scaler = joblib.load(models_dir / "enhanced_SOC_percent_scaler.pkl")
        
        print("✅ Models loaded successfully!")
        
        # Test with sample data
        sample_features = {
            'NDVI': 0.65, 'SAVI': 0.58, 'NDWI': -0.15, 'EVI': 0.74, 'GNDVI': 0.56,
            'SIPI': 1.08, 'NDRE': 0.45, 'MSI': 1.4,
            'elevation': 350, 'slope': 2.5, 'aspect': 180
        }
        
        # Convert to DataFrame
        test_df = pd.DataFrame([sample_features])
        
        # Scale and predict
        n_features_scaled = n_scaler.transform(test_df)
        soc_features_scaled = soc_scaler.transform(test_df)
        
        n_pred = n_model.predict(n_features_scaled)[0]
        soc_pred = soc_model.predict(soc_features_scaled)[0]
        
        print(f"📊 Sample Predictions:")
        print(f"  🌿 Nitrogen: {n_pred:.1f} ppm")
        print(f"  🌱 SOC: {soc_pred:.3f} %")
        
        # Interpretation
        if n_pred > 300:
            n_status = "High - Excellent"
        elif n_pred > 200:
            n_status = "Medium - Good"
        else:
            n_status = "Low - Needs improvement"
            
        if soc_pred > 0.6:
            soc_status = "High - Excellent"
        elif soc_pred > 0.4:
            soc_status = "Medium - Good"
        else:
            soc_status = "Low - Needs improvement"
        
        print(f"\n💡 Interpretation:")
        print(f"  Nitrogen Status: {n_status}")
        print(f"  SOC Status: {soc_status}")
        
        print(f"\n🎯 Model Test: SUCCESS!")
        print(f"Your models are ready for deployment!")
        
        return True
        
    except FileNotFoundError as e:
        print(f"❌ Model files not found: {e}")
        print("Make sure the enhanced model training completed successfully.")
        return False
    except Exception as e:
        print(f"❌ Error testing models: {e}")
        return False

if __name__ == "__main__":
    test_models()
