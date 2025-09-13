# !/usr/bin/env python3
"""
Enhanced Machine Learning Model Training for 50+ soil samples
Optimized Random Forest models with proper validation
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import json
from pathlib import Path
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from config.config import *

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class EnhancedSoilNutrientPredictor:
    """
    Enhanced ML model trainer for soil nutrient prediction with 50+ samples
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models_dir = OUTPUT_DIR / "models"
        self.reports_dir = OUTPUT_DIR / "reports"
        self.figures_dir = self.reports_dir / "figures"
        
        # Create directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Target nutrients
        self.target_nutrients = ['N_ppm', 'P_ppm', 'K_ppm', 'SOC_percent', 'pH']
        self.models = {}
        self.scalers = {}
        self.model_performance = {}
        
    def load_enhanced_dataset(self) -> pd.DataFrame:
        """Load the enhanced 50-sample feature dataset"""
        dataset_path = PROCESSED_DATA_DIR / "merged_features" / "enhanced_soil_satellite_features.csv"
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Enhanced dataset not found: {dataset_path}")
        
        df = pd.read_csv(dataset_path)
        print(f"✅ Enhanced dataset loaded: {len(df)} samples, {len(df.columns)} features")
        
        return df
    
    def prepare_features_and_targets(self, df: pd.DataFrame):
        """Prepare optimized feature matrix and target variables"""
        print("Preparing features and targets...")
        
        # Define satellite feature columns
        satellite_features = [
            'NDVI', 'SAVI', 'NDWI', 'EVI', 'GNDVI', 'SIPI', 'NDRE', 'MSI',  # Spectral indices
            'elevation', 'slope', 'aspect'  # Terrain features
        ]
        
        # Verify all features exist
        available_features = [col for col in satellite_features if col in df.columns]
        missing_features = set(satellite_features) - set(available_features)
        
        if missing_features:
            print(f"⚠ Missing features: {missing_features}")
        
        print(f"✅ Using {len(available_features)} satellite features")
        print(f"📊 Features: {available_features}")
        
        # Create feature matrix
        X = df[available_features].copy()
        
        # Handle any missing values (should be none with synthetic data)
        if X.isnull().any().any():
            X = X.fillna(X.mean())
            print("⚠ Filled missing values with feature means")
        
        # Create target dictionary
        y_dict = {}
        available_targets = []
        
        for nutrient in self.target_nutrients:
            if nutrient in df.columns:
                y_dict[nutrient] = df[nutrient].copy()
                available_targets.append(nutrient)
        
        print(f"✅ Targets prepared: {available_targets}")
        print(f"📈 Feature matrix shape: {X.shape}")
        
        return X, y_dict, available_features
    
    def train_optimized_models(self, X: pd.DataFrame, y_dict: dict, feature_names: list):
        """Train optimized Random Forest models with proper hyperparameter tuning"""
        print("\n=== Training Enhanced Random Forest Models ===")
        
        results = {}
        
        for nutrient, y in y_dict.items():
            print(f"\n🌱 Training model for {nutrient}...")
            
            # Train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=None
            )
            
            print(f"  📊 Split: {len(X_train)} train, {len(X_test)} test samples")
            
            # Feature scaling (optional for Random Forest, but can help)
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train), 
                columns=X_train.columns,
                index=X_train.index
            )
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test),
                columns=X_test.columns, 
                index=X_test.index
            )
            
            # Optimized hyperparameter grid for 50 samples
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 7, 10],
                'min_samples_split': [2, 5, 8],
                'min_samples_leaf': [1, 2, 3],
                'max_features': ['sqrt', 'log2', None]
            }
            
            print(f"  🔧 Hyperparameter tuning with {len(X_train)} training samples...")
            
            # Grid search with cross-validation
            rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
            
            grid_search = GridSearchCV(
                rf_base, param_grid,
                cv=5,  # 5-fold CV works well with 35 training samples
                scoring='r2',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train_scaled, y_train)
            best_model = grid_search.best_estimator_
            
            # Predictions
            y_pred_train = best_model.predict(X_train_scaled)
            y_pred_test = best_model.predict(X_test_scaled)
            
            # Calculate comprehensive metrics
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            # Cross-validation on full dataset
            cv_scores = cross_val_score(
                best_model, X, y, cv=5, scoring='r2', n_jobs=-1
            )
            
            # Feature importance
            feature_importance = dict(zip(feature_names, best_model.feature_importances_))
            
            # Store results
            results[nutrient] = {
                'best_params': grid_search.best_params_,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'feature_importance': feature_importance,
                'train_samples': len(X_train),
                'test_samples': len(X_test)
            }
            
            # Save model and scaler
            model_path = self.models_dir / f"enhanced_{nutrient}_model.pkl"
            scaler_path = self.models_dir / f"enhanced_{nutrient}_scaler.pkl"
            
            joblib.dump(best_model, model_path)
            joblib.dump(scaler, scaler_path)
            
            # Store for class use
            self.models[nutrient] = best_model
            self.scalers[nutrient] = scaler
            self.model_performance[nutrient] = results[nutrient]
            
            # Print results
            print(f"  ✅ {nutrient} Model Performance:")
            print(f"     Best params: {grid_search.best_params_}")
            print(f"     Train R²: {train_r2:.3f}")
            print(f"     Test R²: {test_r2:.3f}")
            print(f"     Test RMSE: {test_rmse:.3f}")
            print(f"     CV R² (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            
            # Performance assessment
            if test_r2 > 0.8:
                print(f"     🏆 EXCELLENT performance!")
            elif test_r2 > 0.6:
                print(f"     ✅ GOOD performance!")
            elif test_r2 > 0.4:
                print(f"     📈 FAIR performance - consider more data")
            else:
                print(f"     ⚠ LOW performance - needs improvement")
        
        return results
    
    def create_enhanced_visualizations(self, X: pd.DataFrame, y_dict: dict, results: dict):
        """Create comprehensive model performance visualizations"""
        print("\n📊 Creating enhanced visualizations...")
        
        plt.style.use('default')
        
        # 1. Model Performance Overview
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        nutrients = list(results.keys())
        test_r2 = [results[n]['test_r2'] for n in nutrients]
        cv_r2_mean = [results[n]['cv_r2_mean'] for n in nutrients]
        cv_r2_std = [results[n]['cv_r2_std'] for n in nutrients]
        test_rmse = [results[n]['test_rmse'] for n in nutrients]
        
        # R² Scores Comparison
        x_pos = np.arange(len(nutrients))
        width = 0.35
        
        bars1 = ax1.bar(x_pos - width/2, test_r2, width, label='Test R²', alpha=0.8, color='skyblue')
        bars2 = ax1.bar(x_pos + width/2, cv_r2_mean, width, label='CV R² (mean)', alpha=0.8, color='lightcoral')
        ax1.errorbar(x_pos + width/2, cv_r2_mean, yerr=cv_r2_std, fmt='none', color='black', capsize=3)
        
        ax1.set_xlabel('Soil Nutrients')
        ax1.set_ylabel('R² Score')
        ax1.set_title('Model Performance Comparison (R²)')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(nutrients)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # RMSE Comparison
        bars3 = ax2.bar(nutrients, test_rmse, alpha=0.8, color='orange')
        ax2.set_xlabel('Soil Nutrients')
        ax2.set_ylabel('RMSE')
        ax2.set_title('Model Error (RMSE)')
        ax2.grid(True, alpha=0.3)
        
        for bar in bars3:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)
        
        # Feature Importance (Average across all models)
        all_features = list(results[nutrients[0]]['feature_importance'].keys())
        avg_importance = {}
        
        for feature in all_features:
            importances = [results[n]['feature_importance'][feature] for n in nutrients]
            avg_importance[feature] = np.mean(importances)
        
        # Sort by importance
        sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:8]  # Top 8 features
        
        feature_names = [f[0] for f in top_features]
        feature_values = [f[1] for f in top_features]
        
        bars4 = ax3.barh(range(len(feature_names)), feature_values, alpha=0.8, color='green')
        ax3.set_yticks(range(len(feature_names)))
        ax3.set_yticklabels(feature_names)
        ax3.set_xlabel('Average Feature Importance')
        ax3.set_title('Top 8 Features (Average Importance)')
        ax3.grid(True, alpha=0.3)
        
        # Model Quality Assessment
        quality_labels = []
        quality_counts = []
        
        for nutrient in nutrients:
            r2 = results[nutrient]['test_r2']
            if r2 > 0.8:
                quality_labels.append('Excellent (>0.8)')
            elif r2 > 0.6:
                quality_labels.append('Good (0.6-0.8)')
            elif r2 > 0.4:
                quality_labels.append('Fair (0.4-0.6)')
            else:
                quality_labels.append('Poor (<0.4)')
        
        from collections import Counter
        quality_counter = Counter(quality_labels)
        
        ax4.pie(quality_counter.values(), labels=quality_counter.keys(), autopct='%1.0f%%',
               colors=['gold', 'lightgreen', 'orange', 'lightcoral'])
        ax4.set_title('Model Quality Distribution')
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'enhanced_model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Individual Nutrient Feature Importance
        if len(nutrients) > 0:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.flatten()
            
            for i, nutrient in enumerate(nutrients):
                if i >= len(axes):
                    break
                
                importance = results[nutrient]['feature_importance']
                sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                
                features = [item[0] for item in sorted_importance]
                values = [item[1] for item in sorted_importance]
                
                bars = axes[i].barh(range(len(features)), values, alpha=0.8)
                axes[i].set_yticks(range(len(features)))
                axes[i].set_yticklabels(features)
                axes[i].set_xlabel('Feature Importance')
                axes[i].set_title(f'{nutrient} - Feature Importance')
                axes[i].grid(True, alpha=0.3)
                
                # Add R² score to title
                r2_score = results[nutrient]['test_r2']
                axes[i].set_title(f'{nutrient} (R²={r2_score:.3f})')
            
            # Hide empty subplots
            for i in range(len(nutrients), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            plt.savefig(self.figures_dir / 'individual_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"✅ Visualizations saved in: {self.figures_dir}")
    
    def generate_comprehensive_report(self, results: dict):
        """Generate comprehensive model performance report"""
        print("\n📋 Generating comprehensive performance report...")
        
        # Performance summary
        avg_test_r2 = np.mean([results[n]['test_r2'] for n in results.keys()])
        avg_cv_r2 = np.mean([results[n]['cv_r2_mean'] for n in results.keys()])
        best_nutrient = max(results.keys(), key=lambda k: results[k]['test_r2'])
        
        # Create comprehensive report
        report = {
            'training_metadata': {
                'training_date': datetime.now().isoformat(),
                'model_type': 'Enhanced Random Forest Regressor',
                'dataset_size': results[list(results.keys())[0]]['train_samples'] + results[list(results.keys())[0]]['test_samples'],
                'train_test_split': f"{results[list(results.keys())[0]]['train_samples']}/{results[list(results.keys())[0]]['test_samples']}",
                'cross_validation_folds': 5
            },
            'performance_summary': {
                'average_test_r2': round(avg_test_r2, 3),
                'average_cv_r2': round(avg_cv_r2, 3),
                'best_performing_nutrient': best_nutrient,
                'best_r2_score': round(results[best_nutrient]['test_r2'], 3)
            },
            'individual_models': results,
            'model_files': {
                nutrient: {
                    'model_file': f"enhanced_{nutrient}_model.pkl",
                    'scaler_file': f"enhanced_{nutrient}_scaler.pkl"
                } for nutrient in results.keys()
            }
        }
        
        # Save detailed report
        report_path = self.reports_dir / "enhanced_model_performance_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Create summary DataFrame
        summary_data = []
        for nutrient, perf in results.items():
            summary_data.append({
                'Nutrient': nutrient,
                'Test_R2': round(perf['test_r2'], 3),
                'CV_R2_Mean': round(perf['cv_r2_mean'], 3),
                'CV_R2_Std': round(perf['cv_r2_std'], 3),
                'Test_RMSE': round(perf['test_rmse'], 3),
                'Test_MAE': round(perf['test_mae'], 3),
                'Top_Feature': max(perf['feature_importance'], key=perf['feature_importance'].get)
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_path = self.reports_dir / "enhanced_model_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        
        print(f"✅ Comprehensive report saved: {report_path}")
        print(f"✅ Summary table saved: {summary_path}")
        
        return report, summary_df

def main():
    """Main enhanced model training workflow"""
    
    print("=== Enhanced Machine Learning Model Training ===\n")
    
    predictor = EnhancedSoilNutrientPredictor()
    
    try:
        # Step 1: Load enhanced dataset
        print("Step 1: Loading enhanced feature dataset...")
        df = predictor.load_enhanced_dataset()
        
        # Step 2: Prepare features and targets
        print("\nStep 2: Preparing features and targets...")
        X, y_dict, feature_names = predictor.prepare_features_and_targets(df)
        
        # Step 3: Train optimized models
        print("\nStep 3: Training optimized Random Forest models...")
        results = predictor.train_optimized_models(X, y_dict, feature_names)
        
        # Step 4: Create visualizations
        print("\nStep 4: Creating enhanced visualizations...")
        predictor.create_enhanced_visualizations(X, y_dict, results)
        
        # Step 5: Generate comprehensive report
        print("\nStep 5: Generating comprehensive report...")
        report, summary_df = predictor.generate_comprehensive_report(results)
        
        # Display final results
        print("\n" + "="*60)
        print("🎉 ENHANCED MODEL TRAINING COMPLETE! 🎉")
        print("="*60)
        
        print(f"\n📊 Final Performance Summary:")
        print(summary_df.to_string(index=False))
        
        # Performance evaluation
        avg_r2 = report['performance_summary']['average_test_r2']
        best_nutrient = report['performance_summary']['best_performing_nutrient']
        best_r2 = report['performance_summary']['best_r2_score']
        
        print(f"\n🏆 Best Model: {best_nutrient} (R² = {best_r2})")
        print(f"📈 Average Performance: R² = {avg_r2}")
        
        # Overall assessment
        if avg_r2 > 0.8:
            print(f"🌟 OUTSTANDING: Models ready for production deployment!")
        elif avg_r2 > 0.7:
            print(f"✅ EXCELLENT: High-quality models suitable for practical use!")
        elif avg_r2 > 0.6:
            print(f"👍 GOOD: Solid models with room for improvement!")
        else:
            print(f"📈 FAIR: Models show promise but need optimization!")
        
        print(f"\n📁 Generated Files:")
        print(f"  🤖 Models: {predictor.models_dir}/")
        print(f"  📊 Reports: {predictor.reports_dir}/")
        print(f"  📈 Figures: {predictor.figures_dir}/")
        
        print(f"\n🚀 Next Steps:")
        print(f"  1. Review model performance in generated reports")
        print(f"  2. Test models with new soil samples")
        print(f"  3. Deploy for soil nutrient prediction")
        print(f"  4. Create crop suitability recommendations")
        
        return results
        
    except Exception as e:
        print(f"❌ Error in model training: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
