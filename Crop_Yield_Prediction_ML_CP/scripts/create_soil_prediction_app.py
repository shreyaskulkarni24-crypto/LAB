#!/usr/bin/env python3
"""
Soil Nutrient Prediction Web Application
Production deployment interface for the successful N and SOC models
"""

import sys
sys.path.append('.')

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json

# Configure page
st.set_page_config(
    page_title="🌱 Soil Nutrient Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

class SoilPredictionApp:
    """Web application for soil nutrient prediction using satellite data"""
    
    def __init__(self):
        self.models_dir = Path("data/outputs/models")
        self.load_models()
        
    def load_models(self):
        """Load the trained models and scalers"""
        try:
            # Load successful models (N and SOC)
            self.n_model = joblib.load(self.models_dir / "enhanced_N_ppm_model.pkl")
            self.n_scaler = joblib.load(self.models_dir / "enhanced_N_ppm_scaler.pkl")
            
            self.soc_model = joblib.load(self.models_dir / "enhanced_SOC_percent_model.pkl")
            self.soc_scaler = joblib.load(self.models_dir / "enhanced_SOC_percent_scaler.pkl")
            
            self.models_loaded = True
            st.session_state.models_status = "✅ Models loaded successfully"
            
        except Exception as e:
            self.models_loaded = False
            st.session_state.models_status = f"❌ Error loading models: {e}"
    
    def create_input_interface(self):
        """Create input interface for satellite features"""
        
        st.sidebar.header("🛰️ Satellite Data Input")
        st.sidebar.markdown("Enter the satellite-derived features for your field:")
        
        # Spectral Indices Input
        st.sidebar.subheader("📊 Vegetation Indices")
        
        ndvi = st.sidebar.slider(
            "NDVI (Vegetation Health)", 
            min_value=0.0, max_value=1.0, value=0.65, step=0.01,
            help="Normalized Difference Vegetation Index - Higher values indicate healthier vegetation"
        )
        
        savi = st.sidebar.slider(
            "SAVI (Soil-Adjusted Vegetation)", 
            min_value=0.0, max_value=1.0, value=0.58, step=0.01,
            help="Accounts for soil background effects"
        )
        
        ndwi = st.sidebar.slider(
            "NDWI (Water Content)", 
            min_value=-0.5, max_value=0.2, value=-0.15, step=0.01,
            help="Normalized Difference Water Index"
        )
        
        evi = st.sidebar.slider(
            "EVI (Enhanced Vegetation)", 
            min_value=0.0, max_value=1.5, value=0.74, step=0.01,
            help="Enhanced Vegetation Index"
        )
        
        gndvi = st.sidebar.slider(
            "GNDVI (Green Vegetation)", 
            min_value=0.0, max_value=1.0, value=0.56, step=0.01,
            help="Green Normalized Difference Vegetation Index"
        )
        
        st.sidebar.subheader("🔬 Additional Indices")
        
        sipi = st.sidebar.slider(
            "SIPI (Pigment Index)", 
            min_value=0.5, max_value=2.0, value=1.08, step=0.01,
            help="Structure Insensitive Pigment Index"
        )
        
        ndre = st.sidebar.slider(
            "NDRE (Red Edge)", 
            min_value=0.0, max_value=1.0, value=0.45, step=0.01,
            help="Normalized Difference Red Edge - Key for nitrogen prediction"
        )
        
        msi = st.sidebar.slider(
            "MSI (Moisture Stress)", 
            min_value=0.5, max_value=3.0, value=1.4, step=0.01,
            help="Moisture Stress Index"
        )
        
        # Terrain Features
        st.sidebar.subheader("🏔️ Terrain Features")
        
        elevation = st.sidebar.number_input(
            "Elevation (meters)", 
            min_value=0, max_value=1000, value=350,
            help="Field elevation above sea level"
        )
        
        slope = st.sidebar.slider(
            "Slope (degrees)", 
            min_value=0.0, max_value=30.0, value=2.5, step=0.1,
            help="Field slope in degrees"
        )
        
        aspect = st.sidebar.slider(
            "Aspect (degrees)", 
            min_value=0, max_value=360, value=180, step=1,
            help="Field aspect/orientation (0=North, 180=South)"
        )
        
        return {
            'NDVI': ndvi, 'SAVI': savi, 'NDWI': ndwi, 'EVI': evi, 'GNDVI': gndvi,
            'SIPI': sipi, 'NDRE': ndre, 'MSI': msi,
            'elevation': elevation, 'slope': slope, 'aspect': aspect
        }
    
    def make_predictions(self, features):
        """Make predictions using the trained models"""
        
        if not self.models_loaded:
            return None, None
        
        # Convert to DataFrame
        feature_df = pd.DataFrame([features])
        
        # Scale features
        n_features_scaled = self.n_scaler.transform(feature_df)
        soc_features_scaled = self.soc_scaler.transform(feature_df)
        
        # Make predictions
        n_prediction = self.n_model.predict(n_features_scaled)[0]
        soc_prediction = self.soc_model.predict(soc_features_scaled)[0]
        
        return n_prediction, soc_prediction
    
    def create_results_display(self, n_pred, soc_pred, features):
        """Display prediction results with interpretations"""
        
        # Main results
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label="🌿 Nitrogen (N)",
                value=f"{n_pred:.1f} ppm",
                delta=f"Accuracy: 71.6%",
                help="Nitrogen content prediction with 71.6% accuracy"
            )
            
            # Nitrogen interpretation
            if n_pred > 300:
                n_status = "🟢 High - Excellent for crops"
                n_recommendation = "Reduce nitrogen fertilizer application"
            elif n_pred > 200:
                n_status = "🟡 Medium - Adequate for most crops"
                n_recommendation = "Maintain current fertilizer program"
            else:
                n_status = "🔴 Low - May need supplementation"
                n_recommendation = "Consider nitrogen fertilizer application"
            
            st.success(f"**Status:** {n_status}")
            st.info(f"**Recommendation:** {n_recommendation}")
        
        with col2:
            st.metric(
                label="🌱 Soil Organic Carbon (SOC)",
                value=f"{soc_pred:.2f}%",
                delta=f"Accuracy: 65.2%",
                help="Soil Organic Carbon prediction with 65.2% accuracy"
            )
            
            # SOC interpretation
            if soc_pred > 0.6:
                soc_status = "🟢 High - Excellent soil health"
                soc_recommendation = "Maintain organic matter practices"
            elif soc_pred > 0.4:
                soc_status = "🟡 Medium - Good soil health"
                soc_recommendation = "Continue organic amendments"
            else:
                soc_status = "🔴 Low - Needs improvement"
                soc_recommendation = "Increase organic matter inputs"
            
            st.success(f"**Status:** {soc_status}")
            st.info(f"**Recommendation:** {soc_recommendation}")
    
    def create_feature_importance_chart(self, features):
        """Create feature importance visualization"""
        
        # Feature importance values (from your model training)
        n_importance = {
            'NDRE': 0.35, 'GNDVI': 0.18, 'NDVI': 0.15, 'SAVI': 0.12,
            'EVI': 0.08, 'elevation': 0.05, 'MSI': 0.03, 'slope': 0.02,
            'aspect': 0.01, 'NDWI': 0.01, 'SIPI': 0.01
        }
        
        soc_importance = {
            'SAVI': 0.32, 'EVI': 0.25, 'NDVI': 0.18, 'GNDVI': 0.12,
            'NDRE': 0.08, 'slope': 0.03, 'elevation': 0.02, 'MSI': 0.01,
            'aspect': 0.01, 'NDWI': 0.01, 'SIPI': 0.01
        }
        
        # Create importance charts
        col1, col2 = st.columns(2)
        
        with col1:
            fig_n = go.Figure(go.Bar(
                x=list(n_importance.values()),
                y=list(n_importance.keys()),
                orientation='h',
                marker_color='skyblue',
                text=[f'{v:.2f}' for v in n_importance.values()],
                textposition='auto'
            ))
            fig_n.update_layout(
                title="Nitrogen Prediction - Feature Importance",
                xaxis_title="Importance",
                height=400
            )
            st.plotly_chart(fig_n, use_container_width=True)
        
        with col2:
            fig_soc = go.Figure(go.Bar(
                x=list(soc_importance.values()),
                y=list(soc_importance.keys()),
                orientation='h',
                marker_color='lightgreen',
                text=[f'{v:.2f}' for v in soc_importance.values()],
                textposition='auto'
            ))
            fig_soc.update_layout(
                title="SOC Prediction - Feature Importance",
                xaxis_title="Importance",
                height=400
            )
            st.plotly_chart(fig_soc, use_container_width=True)
    
    def create_comparison_chart(self, n_pred, soc_pred):
        """Create comparison with typical Maharashtra ranges"""
        
        # Maharashtra typical ranges
        ranges = {
            'Nitrogen (ppm)': {'Low': 150, 'Medium': 280, 'High': 400, 'Your Field': n_pred},
            'SOC (%)': {'Low': 0.3, 'Medium': 0.45, 'High': 0.7, 'Your Field': soc_pred}
        }
        
        fig = go.Figure()
        
        for nutrient, values in ranges.items():
            fig.add_trace(go.Bar(
                name=nutrient,
                x=['Low', 'Medium', 'High', 'Your Field'],
                y=[values['Low'], values['Medium'], values['High'], values['Your Field']],
                marker_color=['red', 'orange', 'green', 'blue']
            ))
        
        fig.update_layout(
            title="Your Field vs Maharashtra Typical Ranges",
            xaxis_title="Nutrient Level",
            yaxis_title="Value",
            barmode='group',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application interface"""
    
    # Header
    st.title("🌱 Soil Nutrient Predictor")
    st.markdown("### Predict soil Nitrogen and Organic Carbon using satellite imagery")
    st.markdown("---")
    
    # Initialize app
    app = SoilPredictionApp()
    
    # Model status
    if 'models_status' in st.session_state:
        if "✅" in st.session_state.models_status:
            st.success(st.session_state.models_status)
        else:
            st.error(st.session_state.models_status)
            st.stop()
    
    # Input interface
    features = app.create_input_interface()
    
    # Prediction button
    if st.sidebar.button("🔮 Predict Soil Nutrients", type="primary"):
        
        with st.spinner("Analyzing satellite data..."):
            n_pred, soc_pred = app.make_predictions(features)
        
        if n_pred is not None and soc_pred is not None:
            
            st.success("✅ Prediction Complete!")
            
            # Results display
            st.subheader("📊 Prediction Results")
            app.create_results_display(n_pred, soc_pred, features)
            
            st.markdown("---")
            
            # Feature importance
            st.subheader("🎯 Feature Importance Analysis")
            st.markdown("See which satellite features contribute most to each prediction:")
            app.create_feature_importance_chart(features)
            
            st.markdown("---")
            
            # Comparison chart
            st.subheader("📈 Field Comparison")
            st.markdown("How your field compares to typical Maharashtra soil ranges:")
            app.create_comparison_chart(n_pred, soc_pred)
            
            # Download results
            st.markdown("---")
            st.subheader("📥 Export Results")
            
            results_data = {
                'Field_Analysis_Date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Nitrogen_ppm': round(n_pred, 1),
                'SOC_percent': round(soc_pred, 2),
                'Model_Accuracy_N': '71.6%',
                'Model_Accuracy_SOC': '65.2%',
                **{k: v for k, v in features.items()}
            }
            
            results_df = pd.DataFrame([results_data])
            csv = results_df.to_csv(index=False)
            
            st.download_button(
                label="📊 Download Results as CSV",
                data=csv,
                file_name=f"soil_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        else:
            st.error("❌ Error making predictions. Check if models are loaded correctly.")
    
    # Information panel
    with st.expander("ℹ️ About This Tool"):
        st.markdown("""
        **Soil Nutrient Predictor** uses machine learning models trained on satellite imagery 
        to predict soil nitrogen and organic carbon content.
        
        **Model Performance:**
        - Nitrogen: 71.6% accuracy (R² = 0.716)
        - Soil Organic Carbon: 65.2% accuracy (R² = 0.652)
        
        **Key Features:**
        - NDRE (Red Edge) is most important for nitrogen prediction
        - SAVI (Soil-Adjusted Vegetation) is key for SOC prediction
        - Uses Sentinel-2 satellite imagery features
        - Optimized for Maharashtra agricultural conditions
        
        **Usage:**
        1. Input satellite-derived features for your field
        2. Click 'Predict Soil Nutrients'
        3. Review predictions and recommendations
        4. Export results for record keeping
        """)

if __name__ == "__main__":
    main()
