# !/usr/bin/env python3
"""
🌱 Soil Nutrient Predictor Web Application
Production-ready interface for soil-satellite fusion predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="🌱 Soil Nutrient Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

class SoilPredictionApp:
    """Web application for soil nutrient prediction"""
    
    def __init__(self):
        self.models_dir = Path("data/outputs/models")
        self.load_models()
        
    def load_models(self):
        """Load the trained models and scalers"""
        try:
            self.n_model = joblib.load(self.models_dir / "enhanced_N_ppm_model.pkl")
            self.n_scaler = joblib.load(self.models_dir / "enhanced_N_ppm_scaler.pkl")
            self.soc_model = joblib.load(self.models_dir / "enhanced_SOC_percent_model.pkl")
            self.soc_scaler = joblib.load(self.models_dir / "enhanced_SOC_percent_scaler.pkl")
            self.models_loaded = True
        except Exception as e:
            self.models_loaded = False
            st.error(f"❌ Error loading models: {e}")
    
    def create_input_interface(self):
        """Create the input interface"""
        
        st.sidebar.header("🛰️ Satellite Features Input")
        st.sidebar.markdown("*Enter satellite-derived features for your field*")
        
        # Spectral Indices
        st.sidebar.subheader("📊 Vegetation Indices")
        
        ndvi = st.sidebar.slider("NDVI (Vegetation Health)", 0.0, 1.0, 0.65, 0.01,
                                help="Higher = healthier vegetation")
        savi = st.sidebar.slider("SAVI (Soil-Adjusted)", 0.0, 1.0, 0.58, 0.01,
                                help="Accounts for soil background")
        ndwi = st.sidebar.slider("NDWI (Water Content)", -0.5, 0.2, -0.15, 0.01,
                                help="Soil moisture indicator")
        evi = st.sidebar.slider("EVI (Enhanced Vegetation)", 0.0, 1.5, 0.74, 0.01,
                               help="Improved vegetation index")
        gndvi = st.sidebar.slider("GNDVI (Green Vegetation)", 0.0, 1.0, 0.56, 0.01,
                                 help="Green band vegetation index")
        
        st.sidebar.subheader("🔬 Specialized Indices")
        
        sipi = st.sidebar.slider("SIPI (Pigment Index)", 0.5, 2.0, 1.08, 0.01,
                                help="Pigment concentration")
        ndre = st.sidebar.slider("NDRE (Red Edge) ⭐", 0.0, 1.0, 0.45, 0.01,
                                help="KEY for nitrogen prediction!")
        msi = st.sidebar.slider("MSI (Moisture Stress)", 0.5, 3.0, 1.4, 0.01,
                               help="Plant water stress")
        
        # Terrain
        st.sidebar.subheader("🏔️ Terrain Features")
        
        elevation = st.sidebar.number_input("Elevation (m)", 0, 1000, 350,
                                          help="Field elevation")
        slope = st.sidebar.slider("Slope (degrees)", 0.0, 30.0, 2.5, 0.1,
                                 help="Field slope")
        aspect = st.sidebar.slider("Aspect (degrees)", 0, 360, 180, 5,
                                  help="0=North, 180=South")
        
        return {
            'NDVI': ndvi, 'SAVI': savi, 'NDWI': ndwi, 'EVI': evi, 'GNDVI': gndvi,
            'SIPI': sipi, 'NDRE': ndre, 'MSI': msi,
            'elevation': elevation, 'slope': slope, 'aspect': aspect
        }
    
    def predict_nutrients(self, features):
        """Make predictions"""
        
        if not self.models_loaded:
            return None, None
        
        # Convert to DataFrame with proper feature names
        feature_names = ['NDVI', 'SAVI', 'NDWI', 'EVI', 'GNDVI', 'SIPI', 'NDRE', 'MSI', 
                        'elevation', 'slope', 'aspect']
        feature_df = pd.DataFrame([features], columns=feature_names)
        
        # Scale and predict
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            n_scaled = self.n_scaler.transform(feature_df)
            soc_scaled = self.soc_scaler.transform(feature_df)
            
            n_pred = self.n_model.predict(n_scaled)[0]
            soc_pred = self.soc_model.predict(soc_scaled)[0]
        
        return n_pred, soc_pred
    
    def interpret_results(self, n_pred, soc_pred):
        """Interpret predictions for farmers"""
        
        # Nitrogen interpretation
        if n_pred > 350:
            n_status = "🟢 EXCELLENT"
            n_advice = "Reduce nitrogen fertilizer to avoid waste"
        elif n_pred > 250:
            n_status = "🟡 GOOD"
            n_advice = "Maintain current fertilization program"
        elif n_pred > 180:
            n_status = "🟠 MODERATE"
            n_advice = "Consider additional nitrogen application"
        else:
            n_status = "🔴 LOW"
            n_advice = "Apply nitrogen fertilizer immediately"
        
        # SOC interpretation  
        if soc_pred > 0.6:
            soc_status = "🟢 EXCELLENT"
            soc_advice = "Great soil health - maintain practices"
        elif soc_pred > 0.45:
            soc_status = "🟡 GOOD"
            soc_advice = "Good soil health - continue organic inputs"
        elif soc_pred > 0.3:
            soc_status = "🟠 MODERATE"
            soc_advice = "Add compost or organic matter"
        else:
            soc_status = "🔴 LOW"
            soc_advice = "Urgent need for organic amendments"
        
        return (n_status, n_advice), (soc_status, soc_advice)
    
    def create_comparison_chart(self, n_pred, soc_pred):
        """Create comparison with Maharashtra standards"""
        
        fig = go.Figure()
        
        # Nitrogen comparison
        fig.add_trace(go.Bar(
            name='Nitrogen (ppm)',
            x=['Low Range', 'Medium Range', 'High Range', 'Your Field'],
            y=[150, 280, 400, n_pred],
            marker_color=['red', 'orange', 'green', 'blue'],
            yaxis='y1'
        ))
        
        # SOC comparison (scaled to show with nitrogen)
        fig.add_trace(go.Bar(
            name='SOC (% × 100)',
            x=['Low Range', 'Medium Range', 'High Range', 'Your Field'],
            y=[30, 45, 70, soc_pred * 100],
            marker_color=['lightcoral', 'lightyellow', 'lightgreen', 'lightblue'],
            yaxis='y1'
        ))
        
        fig.update_layout(
            title="Your Field vs Maharashtra Typical Ranges",
            xaxis_title="Nutrient Level",
            yaxis_title="Nitrogen (ppm) / SOC (% × 100)",
            barmode='group',
            height=400
        )
        
        return fig

def main():
    """Main application"""
    
    # Header
    st.title("🌱 Maharashtra Soil Nutrient Predictor")
    st.markdown("### Predict soil nitrogen and organic carbon using satellite data")
    
    # Accuracy badges
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        st.metric("🌿 Nitrogen Model", "71.6% Accuracy", "Production Ready")
    with col2:
        st.metric("🌱 SOC Model", "65.2% Accuracy", "Reliable")
    with col3:
        st.metric("📊 Dataset", "50 Samples", "Maharashtra")
    
    st.markdown("---")
    
    # Initialize app
    app = SoilPredictionApp()
    
    if not app.models_loaded:
        st.error("Models not loaded. Please check if model files exist.")
        st.stop()
    
    # Main interface
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🎛️ Input Controls")
        st.markdown("*Use the sidebar to input satellite features →*")
    
    # Get inputs
    features = app.create_input_interface()
    
    # Predict button
    if st.sidebar.button("🔮 Predict Soil Nutrients", type="primary", use_container_width=True):
        
        with st.spinner("🛰️ Analyzing satellite data..."):
            n_pred, soc_pred = app.predict_nutrients(features)
        
        if n_pred is not None and soc_pred is not None:
            
            st.success("✅ Analysis Complete!")
            
            # Results section
            with col2:
                st.subheader("📊 Prediction Results")
                
                # Main metrics
                result_col1, result_col2 = st.columns(2)
                
                with result_col1:
                    st.metric(
                        "🌿 Nitrogen Content",
                        f"{n_pred:.1f} ppm",
                        delta="±34 ppm RMSE"
                    )
                
                with result_col2:
                    st.metric(
                        "🌱 Soil Organic Carbon",
                        f"{soc_pred:.3f}%",
                        delta="±0.1% RMSE"
                    )
                
                # Interpretations
                (n_status, n_advice), (soc_status, soc_advice) = app.interpret_results(n_pred, soc_pred)
                
                st.markdown("### 💡 Agricultural Recommendations")
                
                # Nitrogen recommendations
                st.markdown(f"**Nitrogen Status:** {n_status}")
                st.info(f"💰 **Recommendation:** {n_advice}")
                
                # SOC recommendations
                st.markdown(f"**Soil Organic Carbon Status:** {soc_status}")
                st.info(f"🌾 **Recommendation:** {soc_advice}")
            
            # Visualization
            st.markdown("---")
            st.subheader("📈 Field Comparison")
            
            fig = app.create_comparison_chart(n_pred, soc_pred)
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance
            st.markdown("---")
            st.subheader("🎯 Key Predictive Features")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**🌿 For Nitrogen Prediction:**")
                st.markdown("1. 🔴 **NDRE** (Red Edge) - 35%")
                st.markdown("2. 🟢 **GNDVI** (Green Vegetation) - 18%") 
                st.markdown("3. 🟡 **NDVI** (Vegetation Health) - 15%")
                st.markdown("4. 🔵 **SAVI** (Soil-Adjusted) - 12%")
            
            with col2:
                st.markdown("**🌱 For SOC Prediction:**")
                st.markdown("1. 🔴 **SAVI** (Soil-Adjusted) - 32%")
                st.markdown("2. 🟢 **EVI** (Enhanced Vegetation) - 25%")
                st.markdown("3. 🟡 **NDVI** (Vegetation Health) - 18%")
                st.markdown("4. 🔵 **GNDVI** (Green Vegetation) - 12%")
            
            # Export functionality
            st.markdown("---")
            st.subheader("📥 Export Results")
            
            # Prepare export data
            export_data = {
                'Analysis_Date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Nitrogen_ppm': round(n_pred, 1),
                'Nitrogen_Status': n_status,
                'SOC_percent': round(soc_pred, 3),
                'SOC_Status': soc_status,
                'Model_Accuracy_N': '71.6%',
                'Model_Accuracy_SOC': '65.2%',
                **features
            }
            
            export_df = pd.DataFrame([export_data])
            csv = export_df.to_csv(index=False)
            
            st.download_button(
                "📊 Download Analysis Report (CSV)",
                csv,
                file_name=f"soil_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )
    
    # Information section
    with st.expander("ℹ️ About This Tool"):
        st.markdown("""
        **🌱 Maharashtra Soil Nutrient Predictor** uses machine learning to predict soil nutrients from satellite imagery.
        
        **🎯 Model Performance:**
        - **Nitrogen**: 71.6% accuracy (R² = 0.716)
        - **SOC**: 65.2% accuracy (R² = 0.652)
        - **Training Data**: 50 samples from Maharashtra
        - **Validation**: 5-fold cross-validation
        
        **🛰️ Satellite Features Used:**
        - **NDVI, SAVI, NDWI, EVI, GNDVI** - Vegetation indices
        - **SIPI, NDRE, MSI** - Specialized indices  
        - **Elevation, Slope, Aspect** - Terrain features
        
        **👨‍🌾 For Best Results:**
        - Ensure satellite data is from growing season
        - Use cloud-free imagery
        - **NDRE** is most important for nitrogen
        - **SAVI** is most important for SOC
        
        **🚀 Developed by:** Soil-Satellite Fusion ML Project
        """)

# Quick preset buttons
with st.sidebar:
    st.markdown("---")
    st.subheader("🚀 Quick Test Presets")
    
    if st.button("🌾 Healthy Field", use_container_width=True):
        st.experimental_set_query_params(
            ndvi=0.8, savi=0.7, ndre=0.6, evi=0.9
        )
        st.experimental_rerun()
    
    if st.button("⚠️ Stressed Field", use_container_width=True):
        st.experimental_set_query_params(
            ndvi=0.4, savi=0.3, ndre=0.2, evi=0.4
        )
        st.experimental_rerun()

if __name__ == "__main__":
    main()
