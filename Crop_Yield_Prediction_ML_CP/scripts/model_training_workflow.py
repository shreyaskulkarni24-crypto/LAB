# !/usr/bin/env python3
"""
Machine Learning Model Training Workflow for Soil-Satellite Fusion Project
Trains Random Forest models to predict soil nutrients from satellite features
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

# Import custom modules
from config.config import *

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SoilNutrientPredictor:
    """
    Machine Learning model trainer for soil nutrient prediction using satellite features
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models_dir = OUTPUT_DIR / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Target nutrients to predict
        self.target_nutrients = TARGET_NUTRIENTS
        self.models = {}
        self.feature_importance = {}
        self.model_performance = {}
        
    def load_features_dataset(self, dataset_path: str = None) -> pd.DataFrame:
        """
        Load the processed feature dataset
        """
        if dataset_path is None:
            dataset_path = PROCESSED_DATA_DIR / "merged_features" / "soil_satellite_features.csv"
        
        print("Loading processed feature dataset...")
        df = pd.read_csv(dataset_path)
        
        print(f"✓ Dataset loaded: {len(df)} samples")
        print(f"✓ Features: {len(df.columns)} columns")
        print(f"✓ Target nutrients: {self.target_nutrients}")
        
        return df
    
    def prepare_features_and_targets(self, df: pd.DataFrame):
        """
        Prepare feature matrix and target variables
        """
        print("Preparing features and targets...")
        
        # Define feature columns (exclude soil nutrients and metadata)
        exclude_cols = ['sample_id', 'latitude', 'longitude'] + self.target_nutrients
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Remove any features with all NaN values
        feature_cols = [col for col in feature_cols if not df[col].isna().all()]
        
        print(f"✓ Feature columns: {feature_cols}")
        
        # Create feature matrix
        X = df[feature_cols].fillna(df[feature_cols].mean())
        
        # Create target dictionary
        y_dict = {}
        for nutrient in self.target_nutrients:
            if nutrient in df.columns:
                y_dict[nutrient] = df[nutrient].fillna(df[nutrient].mean())
        
        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Available targets: {list(y_dict.keys())}")
        
        return X, y_dict, feature_cols
    
    def train_models(self, X: pd.DataFrame, y_dict: dict, feature_cols: list):
        """
        Train Random Forest models for each nutrient
        """
        print("\nTraining Random Forest models...")
        
        # Scale features for better performance
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X), 
            columns=X.columns, 
            index=X.index
        )
        
        # Save scaler
        joblib.dump(scaler, self.models_dir / "feature_scaler.pkl")
        
        results = {}
        
        for nutrient, y in y_dict.items():
            print(f"\n--- Training model for {nutrient} ---")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, 
                test_size=TEST_SIZE, 
                random_state=RANDOM_STATE
            )
            
            # Hyperparameter tuning with GridSearch
            print(f"Performing hyperparameter tuning for {nutrient}...")
            
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf_base = RandomForestRegressor(random_state=RANDOM_STATE)
            
            # Grid search with cross-validation
            grid_search = GridSearchCV(
                rf_base, param_grid, 
                cv=min(CV_FOLDS, len(X_train)), 
                scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # Best model
            best_model = grid_search.best_estimator_
            
            # Predictions
            y_pred_train = best_model.predict(X_train)
            y_pred_test = best_model.predict(X_test)
            
            # Calculate metrics
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            # Cross-validation scores
            cv_scores = cross_val_score(
                best_model, X_scaled, y, 
                cv=min(CV_FOLDS, len(X_scaled)), 
                scoring='r2'
            )
            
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
                'feature_importance': dict(zip(feature_cols, best_model.feature_importances_))
            }
            
            # Save model
            model_path = self.models_dir / f"{nutrient}_model.pkl"
            joblib.dump(best_model, model_path)
            
            # Store for later use
            self.models[nutrient] = best_model
            self.feature_importance[nutrient] = results[nutrient]['feature_importance']
            self.model_performance[nutrient] = results[nutrient]
            
            # Print results
            print(f"✓ {nutrient} Model Performance:")
            print(f"  Best parameters: {grid_search.best_params_}")
            print(f"  Train R²: {train_r2:.3f}")
            print(f"  Test R²: {test_r2:.3f}")  
            print(f"  Test RMSE: {test_rmse:.3f}")
            print(f"  CV R² (mean ± std): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            
        return results
    
    def create_visualizations(self, X: pd.DataFrame, y_dict: dict, results: dict):
        """
        Create performance visualizations
        """
        print("\nCreating model performance visualizations...")
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        fig_dir = OUTPUT_DIR / "reports" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Model Performance Comparison
        nutrients = list(results.keys())
        test_r2_scores = [results[nutrient]['test_r2'] for nutrient in nutrients]
        cv_r2_scores = [results[nutrient]['cv_r2_mean'] for nutrient in nutrients]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # R² Comparison
        x_pos = np.arange(len(nutrients))
        width = 0.35
        
        ax1.bar(x_pos - width/2, test_r2_scores, width, label='Test R²', alpha=0.8)
        ax1.bar(x_pos + width/2, cv_r2_scores, width, label='CV R²', alpha=0.8)
        ax1.set_xlabel('Soil Nutrients')
        ax1.set_ylabel('R² Score')
        ax1.set_title('Model Performance Comparison')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(nutrients)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # RMSE Comparison
        test_rmse_scores = [results[nutrient]['test_rmse'] for nutrient in nutrients]
        ax2.bar(nutrients, test_rmse_scores, alpha=0.8, color='coral')
        ax2.set_xlabel('Soil Nutrients')
        ax2.set_ylabel('RMSE')
        ax2.set_title('Model Error (RMSE)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(fig_dir / 'model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Feature Importance Plot
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, nutrient in enumerate(nutrients[:6]):  # Plot first 6 nutrients
            if i >= len(axes):
                break
                
            importance = results[nutrient]['feature_importance']
            features = list(importance.keys())
            importances = list(importance.values())
            
            # Sort by importance
            sorted_idx = np.argsort(importances)[-10:]  # Top 10 features
            
            axes[i].barh(range(len(sorted_idx)), [importances[j] for j in sorted_idx])
            axes[i].set_yticks(range(len(sorted_idx)))
            axes[i].set_yticklabels([features[j] for j in sorted_idx])
            axes[i].set_xlabel('Feature Importance')
            axes[i].set_title(f'{nutrient} - Top 10 Features')
            axes[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(len(nutrients), len(axes)):
            axes[i].set_visible(False)
            
        plt.tight_layout()
        plt.savefig(fig_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ Visualizations saved in: {fig_dir}")
    
    def generate_model_report(self, results: dict):
        """
        Generate comprehensive model performance report
        """
        print("\nGenerating model performance report...")
        
        # Create report
        report = {
            'model_training_date': datetime.now().isoformat(),
            'dataset_info': {
                'total_samples': len(results),
                'target_nutrients': self.target_nutrients,
                'model_type': 'Random Forest Regressor'
            },
            'model_performance': results,
            'summary': {
                'best_performing_nutrient': max(results.keys(), key=lambda k: results[k]['test_r2']),
                'average_test_r2': np.mean([results[k]['test_r2'] for k in results.keys()]),
                'average_cv_r2': np.mean([results[k]['cv_r2_mean'] for k in results.keys()])
            }
        }
        
        # Save detailed report
        report_path = OUTPUT_DIR / "reports" / "model_performance_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Create summary table
        summary_df = pd.DataFrame({
            'Nutrient': list(results.keys()),
            'Test_R2': [results[k]['test_r2'] for k in results.keys()],
            'CV_R2_Mean': [results[k]['cv_r2_mean'] for k in results.keys()],
            'CV_R2_Std': [results[k]['cv_r2_std'] for k in results.keys()],
            'Test_RMSE': [results[k]['test_rmse'] for k in results.keys()],
            'Test_MAE': [results[k]['test_mae'] for k in results.keys()]
        })
        
        summary_path = OUTPUT_DIR / "reports" / "model_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        
        print(f"✓ Detailed report saved: {report_path}")
        print(f"✓ Summary table saved: {summary_path}")
        
        return report, summary_df

def main():
    """Main model training workflow"""
    
    print("=== Machine Learning Model Training Workflow ===\n")
    
    predictor = SoilNutrientPredictor()
    
    # Step 1: Load dataset
    print("Step 1: Loading processed feature dataset...")
    df = predictor.load_features_dataset()
    
    # Step 2: Prepare features and targets
    print("\nStep 2: Preparing features and targets...")
    X, y_dict, feature_cols = predictor.prepare_features_and_targets(df)
    
    # Step 3: Train models
    print("\nStep 3: Training Random Forest models...")
    results = predictor.train_models(X, y_dict, feature_cols)
    
    # Step 4: Create visualizations
    print("\nStep 4: Creating visualizations...")
    predictor.create_visualizations(X, y_dict, results)
    
    # Step 5: Generate report
    print("\nStep 5: Generating performance report...")
    report, summary_df = predictor.generate_model_report(results)
    
    # Display final results
    print("\n=== Model Training Complete! ===")
    print("\n📊 Model Performance Summary:")
    print(summary_df.round(3).to_string(index=False))
    
    print(f"\n📁 Generated Files:")
    print(f"  - Models: {predictor.models_dir}/")
    print(f"  - Performance Report: data/outputs/reports/model_performance_report.json")
    print(f"  - Visualizations: data/outputs/reports/figures/")
    
    best_nutrient = report['summary']['best_performing_nutrient']
    avg_r2 = report['summary']['average_test_r2']
    
    print(f"\n🏆 Best Performing Model: {best_nutrient}")
    print(f"📈 Average R² Score: {avg_r2:.3f}")
    
    # Model validation status
    if avg_r2 > 0.8:
        print("🎯 Status: EXCELLENT model performance! Ready for deployment.")
    elif avg_r2 > 0.6:
        print("✅ Status: GOOD model performance! Suitable for practical use.")
    else:
        print("⚠️ Status: Model needs improvement. Consider more data or features.")
    
    print(f"\n🚀 Next Step: Ready for Crop Suitability Mapping!")
    print(f"    Run: python scripts/crop_suitability_workflow.py")
    
    return results

if __name__ == "__main__":
    main()
