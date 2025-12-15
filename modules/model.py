"""
Model Module - ML Pipeline with Calibration & Cost Curve Optimization
Trains robust classifiers with business-aware threshold selection and temporal validation
Includes baseline models and model persistence
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc,
    f1_score, brier_score_loss, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import pickle
import joblib
import json
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════
# TEMPORAL VALIDATION UTILITIES
# ═══════════════════════════════════════════════════════════════

def temporal_train_test_split(X, y, date_column=None, test_size=0.3, date_values=None):
    """
    Time-based train/test split for realistic temporal validation
    
    Args:
        X: Feature DataFrame
        y: Target Series
        date_column: Name of date column (if in X)
        test_size: Fraction for test set
        date_values: Optional array of date values (if not in X)
    
    Returns:
        X_train, X_test, y_train, y_test, split_date
    """
    if date_values is not None:
        dates = pd.to_datetime(date_values)
    elif date_column and date_column in X.columns:
        dates = pd.to_datetime(X[date_column])
    else:
        # Fallback: use index as proxy for time
        print("  ⚠️  No date column found, using index as time proxy")
        dates = pd.Series(range(len(X)), index=X.index)
    
    # Sort by date
    sorted_indices = dates.argsort()
    split_idx = int(len(X) * (1 - test_size))
    
    train_indices = sorted_indices[:split_idx]
    test_indices = sorted_indices[split_idx:]
    
    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]
    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]
    
    split_date = dates.iloc[sorted_indices[split_idx]] if hasattr(dates.iloc[0], 'date') else f"Index {split_idx}"
    
    print(f"  📅 Temporal Split at: {split_date}")
    print(f"     Train: {len(X_train)} samples ({y_train.sum()} delayed)")
    print(f"     Test:  {len(X_test)} samples ({y_test.sum()} delayed)")
    
    return X_train, X_test, y_train, y_test, split_date


# ═══════════════════════════════════════════════════════════════
# BASELINE MODELS
# ═══════════════════════════════════════════════════════════════

class BaselineModels:
    """Simple baseline models for honest lift comparison"""
    
    @staticmethod
    def train_logistic_regression(X_train, y_train, X_test=None, y_test=None):
        """Train simple Logistic Regression baseline"""
        print("\n📊 Training Logistic Regression Baseline...")
        
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            solver='lbfgs'
        )
        
        model.fit(X_train, y_train)
        print("  ✓ Logistic Regression trained")
        
        if X_test is not None and y_test is not None:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            pr_auc = auc(*precision_recall_curve(y_test, y_pred_proba)[:2][::-1])
            print(f"  ROC AUC: {roc_auc:.4f}")
            print(f"  PR AUC:  {pr_auc:.4f}")
        
        return model
    
    @staticmethod
    def no_model_sla_buffer(mmt, buffer_days=1):
        """
        No-model baseline: Add buffer to all SLA promises
        
        "Rule": If (Promised_Days + buffer) < Actual_Days → would be flagged
        
        Returns pseudo-probabilities for comparison
        """
        print(f"\n📏 No-Model Baseline: SLA Buffer = +{buffer_days} day(s)...")
        
        if 'Promised_Delivery_Days' not in mmt.columns or 'Actual_Delivery_Days' not in mmt.columns:
            print("  ⚠️  Missing delivery columns, returning uniform 0.5")
            return np.full(len(mmt), 0.5)
        
        # Calculate slack
        promised = mmt['Promised_Delivery_Days'].fillna(3)
        actual = mmt['Actual_Delivery_Days'].fillna(3)
        
        # Slack = (Promised + Buffer) - Actual
        # Negative slack → likely delayed
        slack = (promised + buffer_days) - actual
        
        # Convert to pseudo-probability using sigmoid
        # slack < 0 → p > 0.5 (likely delay)
        # slack > 0 → p < 0.5 (likely on-time)
        pseudo_proba = 1 / (1 + np.exp(slack))
        
        print(f"  Generated pseudo-probabilities for {len(mmt)} orders")
        
        return pseudo_proba
    
    @staticmethod
    def always_predict_majority(y_train, n_samples):
        """
        Naive baseline: always predict majority class
        
        Returns constant probability
        """
        majority_class_prob = y_train.mean()
        print(f"\n🎯 Naive Baseline: Always predict delay_rate={majority_class_prob:.3f}")
        
        return np.full(n_samples, majority_class_prob)


class DelayPredictor:
    """Enterprise-grade delay prediction with calibration"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.calibrated_model = None
        self.feature_names = None
        self.metrics = {}
        self.best_threshold = 0.5
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def prepare_data(self, X, y, test_size=0.3, validation_size=0.5, balance_train=True):
        """Split data with stratification and optional SMOTE"""
        print("\n📊 Preparing data splits...")
        
        # Convert all columns to numeric types (XGBoost requirement)
        print("  Converting all features to numeric types...")
        for col in X.columns:
            if X[col].dtype == 'object':
                try:
                    X[col] = pd.to_numeric(X[col], errors='coerce')
                except Exception as e:
                    print(f"    Warning: Could not convert {col} to numeric: {e}")
        
        # Fill any NaN values that resulted from conversion
        X = X.fillna(0)
        
        # Ensure all columns are float64 (standard for ML)
        X = X.astype('float64')
        
        print(f"  ✓ All features converted to numeric (dtype: {X.dtypes.unique()})")
        
        # First split: train vs temp (test+val)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state,
            stratify=y
        )
        
        # Second split: test vs validation
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=validation_size, random_state=self.random_state,
            stratify=y_temp
        )
        
        print(f"  Train: {len(X_train)} samples ({y_train.sum()} delayed)")
        print(f"  Val:   {len(X_val)} samples ({y_val.sum()} delayed)")
        print(f"  Test:  {len(X_test)} samples ({y_test.sum()} delayed)")
        
        # Optional: Balance training data with SMOTE
        if balance_train and y_train.sum() > 0 and len(y_train) - y_train.sum() > 0:
            print("  Applying SMOTE to balance training data...")
            try:
                smote = SMOTE(random_state=self.random_state)
                X_train, y_train = smote.fit_resample(X_train, y_train)
                print(f"  After SMOTE: {len(X_train)} samples ({y_train.sum()} delayed)")
            except Exception as e:
                print(f"  SMOTE failed: {e}, continuing without balancing")
        
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        self.feature_names = list(X.columns)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_random_forest(self, n_estimators=100, max_depth=10):
        """Train Random Forest classifier"""
        print("\n🌲 Training Random Forest...")
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("  ✓ Random Forest trained")
        
        return self.model
    
    def train_xgboost(self, n_estimators=100, max_depth=6, C_FN=5000, C_FP=500):
        """Train XGBoost with cost-sensitive learning
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            C_FN: Cost of False Negative (₹ per missed delay)
            C_FP: Cost of False Positive (₹ per unnecessary action)
        """
        print("\n🚀 Training XGBoost with Cost-Sensitive Learning...")
        print(f"  💰 Cost Ratio: C_FN=₹{C_FN:,.0f} | C_FP=₹{C_FP:,.0f}")
        
        # Calculate scale_pos_weight from business costs (not just counts)
        # Higher C_FN → penalize missed delays more → higher weight for positive class
        scale_pos = max(int(C_FN / max(C_FP, 1)), 1)
        scale_pos_weight = scale_pos  # Use cost-based scaling
        print(f"  ⚖️ scale_pos_weight={scale_pos_weight:.2f} (cost-driven)")
        
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            random_state=self.random_state,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        self.model.fit(self.X_train, self.y_train)
        
        # Store costs for later use
        self.C_FN = C_FN
        self.C_FP = C_FP
        
        print("  ✓ XGBoost trained with business-aware loss")
        
        return self.model
    
    def train_lightgbm(self, n_estimators=100, max_depth=6):
        """Train LightGBM classifier"""
        print("\n💡 Training LightGBM...")
        
        scale_pos_weight = (len(self.y_train) - self.y_train.sum()) / max(self.y_train.sum(), 1)
        
        self.model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            random_state=self.random_state,
            class_weight='balanced',
            verbose=-1
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("  ✓ LightGBM trained")
        
        return self.model
    
    def calibrate_model(self, method='isotonic'):
        """Calibrate probabilities using Platt or Isotonic regression"""
        print(f"\n🎯 Calibrating model ({method})...")
        
        if self.model is None:
            raise ValueError("Must train model first!")
        
        self.calibrated_model = CalibratedClassifierCV(
            self.model,
            method=method,
            cv='prefit'
        )
        
        self.calibrated_model.fit(self.X_val, self.y_val)
        print("  ✓ Model calibrated")
        
        return self.calibrated_model
    
    def temporal_cross_validation(self, X, y, n_splits=5, C_FN=5000, C_FP=500):
        """
        Temporal Cross-Validation for time-series data
        
        Uses TimeSeriesSplit to respect temporal ordering:
        - Split 1: Train on [0:20%] → Test on [20:40%]
        - Split 2: Train on [0:40%] → Test on [40:60%]
        - ...
        
        Returns stability metrics across folds.
        """
        print(f"\n⏰ Running Temporal Cross-Validation ({n_splits} folds)...")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        fold_metrics = []
        fold_costs = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
            print(f"\n  Fold {fold_idx + 1}/{n_splits}:")
            print(f"    Train: {len(train_idx)} samples")
            print(f"    Test:  {len(test_idx)} samples")
            
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_test_fold = X.iloc[test_idx]
            y_test_fold = y.iloc[test_idx]
            
            # Train model for this fold
            scale_pos = max(int(C_FN / max(C_FP, 1)), 1)
            fold_model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                scale_pos_weight=scale_pos,
                eval_metric='logloss',
                use_label_encoder=False
            )
            fold_model.fit(X_train_fold, y_train_fold)
            
            # Predict
            y_pred_proba = fold_model.predict_proba(X_test_fold)[:, 1]
            
            # Compute metrics
            fold_roc_auc = roc_auc_score(y_test_fold, y_pred_proba)
            fold_pr_auc = auc(*precision_recall_curve(y_test_fold, y_pred_proba)[:2][::-1])
            fold_brier = brier_score_loss(y_test_fold, y_pred_proba)
            
            # Compute expected cost at optimal threshold
            thresholds = np.linspace(0.05, 0.95, 19)
            fold_min_cost = float('inf')
            for theta in thresholds:
                y_pred = (y_pred_proba >= theta).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_test_fold, y_pred).ravel()
                cost = C_FN * fn + C_FP * fp
                if cost < fold_min_cost:
                    fold_min_cost = cost
            
            fold_metrics.append({
                'Fold': fold_idx + 1,
                'ROC_AUC': fold_roc_auc,
                'PR_AUC': fold_pr_auc,
                'Brier_Score': fold_brier,
                'Expected_Cost': fold_min_cost
            })
            fold_costs.append(fold_min_cost)
            
            print(f"    ROC AUC: {fold_roc_auc:.4f}")
            print(f"    PR AUC:  {fold_pr_auc:.4f}")
            print(f"    Brier:   {fold_brier:.4f}")
            print(f"    Cost:    ₹{fold_min_cost:,.0f}")
        
        # Summary statistics
        metrics_df = pd.DataFrame(fold_metrics)
        print(f"\n  📊 Temporal CV Summary:")
        print(f"    ROC AUC: {metrics_df['ROC_AUC'].mean():.4f} ± {metrics_df['ROC_AUC'].std():.4f}")
        print(f"    PR AUC:  {metrics_df['PR_AUC'].mean():.4f} ± {metrics_df['PR_AUC'].std():.4f}")
        print(f"    Brier:   {metrics_df['Brier_Score'].mean():.4f} ± {metrics_df['Brier_Score'].std():.4f}")
        print(f"    Cost:    ₹{metrics_df['Expected_Cost'].mean():,.0f} ± ₹{metrics_df['Expected_Cost'].std():,.0f}")
        
        return metrics_df
    
    def evaluate_model(self, X_test=None, y_test=None, use_calibrated=True):
        """Comprehensive model evaluation"""
        print("\n📈 Evaluating model performance...")
        
        if X_test is None:
            X_test = self.X_test
        if y_test is None:
            y_test = self.y_test
        
        model = self.calibrated_model if use_calibrated and self.calibrated_model else self.model
        
        # Predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # ROC AUC
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # PR AUC
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        # F1 Score
        f1 = f1_score(y_test, y_pred)
        
        # Brier Score (calibration metric)
        brier = brier_score_loss(y_test, y_pred_proba)
        
        # Top-decile lift
        top_decile_threshold = np.percentile(y_pred_proba, 90)
        top_decile_mask = y_pred_proba >= top_decile_threshold
        top_decile_lift = y_test[top_decile_mask].mean() / y_test.mean() if y_test.mean() > 0 else 0
        
        self.metrics = {
            'ROC_AUC': roc_auc,
            'PR_AUC': pr_auc,
            'F1_Score': f1,
            'Brier_Score': brier,
            'Top_Decile_Lift': top_decile_lift
        }
        
        print(f"  ROC AUC:          {roc_auc:.4f}")
        print(f"  PR AUC:           {pr_auc:.4f}")
        print(f"  F1 Score:         {f1:.4f}")
        print(f"  Brier Score:      {brier:.4f}")
        print(f"  Top-Decile Lift:  {top_decile_lift:.2f}x")
        
        return self.metrics
    
    def compute_cost_curve(self, C_FN=1000, C_FP=200, X_test=None, y_test=None):
        """
        Compute business cost curve to find optimal threshold
        
        C_FN: Cost of false negative (missed delay) - penalty + churn
        C_FP: Cost of false positive (unnecessary action)
        """
        print(f"\n💰 Computing Business Cost Curve (C_FN=₹{C_FN}, C_FP=₹{C_FP})...")
        
        if X_test is None:
            X_test = self.X_test
        if y_test is None:
            y_test = self.y_test
        
        model = self.calibrated_model if self.calibrated_model else self.model
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        thresholds = np.linspace(0, 1, 101)
        costs = []
        fn_counts = []
        fp_counts = []
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            # Confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            
            # Expected cost
            expected_cost = C_FN * fn + C_FP * fp
            
            costs.append(expected_cost)
            fn_counts.append(fn)
            fp_counts.append(fp)
        
        # Find optimal threshold (minimum cost)
        optimal_idx = np.argmin(costs)
        optimal_threshold = thresholds[optimal_idx]
        min_cost = costs[optimal_idx]
        
        # Validate threshold is reasonable (cap extreme values)
        if optimal_threshold < 0.05:
            print(f"  ⚠️ Optimal threshold ({optimal_threshold:.3f}) is very low!")
            print(f"     This suggests extreme class imbalance or high C_FN/C_FP ratio ({C_FN/C_FP:.1f}:1)")
            print(f"     Capping to 0.15 for practical use (you can override with Manual mode)")
            self.best_threshold = 0.15
            self.best_threshold_raw = optimal_threshold  # Store original for reference
        elif optimal_threshold > 0.95:
            print(f"  ⚠️ Optimal threshold ({optimal_threshold:.3f}) is very high!")
            print(f"     Capping to 0.85 for practical use")
            self.best_threshold = 0.85
            self.best_threshold_raw = optimal_threshold
        else:
            self.best_threshold = optimal_threshold
            self.best_threshold_raw = optimal_threshold
        
        print(f"  ✓ Optimal threshold: {self.best_threshold:.3f}")
        print(f"  ✓ Expected cost at θ*: ₹{min_cost:,.0f}")
        
        cost_curve_df = pd.DataFrame({
            'Threshold': thresholds,
            'Expected_Cost_INR': costs,
            'False_Negatives': fn_counts,
            'False_Positives': fp_counts
        })
        
        return cost_curve_df, self.best_threshold
    
    def get_feature_importance(self, top_n=15):
        """Get feature importance from trained model"""
        if self.model is None:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': self.model.feature_importances_
            }).sort_values('Importance', ascending=False).head(top_n)
            
            return importance_df
        else:
            return None
    
    def predict_proba(self, X, use_calibrated=True):
        """Predict delay probabilities for new data"""
        model = self.calibrated_model if use_calibrated and self.calibrated_model else self.model
        
        if model is None:
            raise ValueError("Must train model first!")
        
        return model.predict_proba(X)[:, 1]
    
    def predict(self, X, threshold=None, use_calibrated=True):
        """Predict delay class with custom threshold"""
        if threshold is None:
            threshold = self.best_threshold
        
        proba = self.predict_proba(X, use_calibrated)
        return (proba >= threshold).astype(int)
    
    def save_model(self, filepath=None, artifacts_dir='artifacts'):
        """
        Save trained model + metadata to disk with joblib
        
        Args:
            filepath: Optional custom path
            artifacts_dir: Directory to save artifacts (default: 'artifacts/')
        
        Saves:
            - model.joblib: Trained model + calibrated model
            - metadata.json: Training info, metrics, costs, threshold
            - feature_list.txt: Feature names
        """
        # Create artifacts directory
        artifacts_path = Path(artifacts_dir)
        artifacts_path.mkdir(exist_ok=True)
        
        # Generate timestamped filename if not provided
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        if filepath is None:
            model_path = artifacts_path / f'model_{timestamp}.joblib'
        else:
            model_path = Path(filepath)
        
        # Save model artifact
        model_data = {
            'model': self.model,
            'calibrated_model': self.calibrated_model,
            'feature_names': self.feature_names,
            'best_threshold': self.best_threshold,
            'metrics': self.metrics,
            'C_FN': getattr(self, 'C_FN', None),
            'C_FP': getattr(self, 'C_FP', None),
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, model_path)
        print(f"✓ Model saved to {model_path}")
        
        # Save metadata JSON
        metadata = {
            'timestamp': timestamp,
            'model_type': type(self.model).__name__,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'best_threshold': float(self.best_threshold) if self.best_threshold else 0.5,
            'metrics': {k: float(v) if isinstance(v, (int, float, np.number)) else str(v) 
                       for k, v in self.metrics.items()} if self.metrics else {},
            'costs': {
                'C_FN': float(self.C_FN) if hasattr(self, 'C_FN') and self.C_FN else None,
                'C_FP': float(self.C_FP) if hasattr(self, 'C_FP') and self.C_FP else None
            },
            'training_samples': {
                'train': len(self.X_train) if self.X_train is not None else 0,
                'val': len(self.X_val) if hasattr(self, 'X_val') and self.X_val is not None else 0,
                'test': len(self.X_test) if self.X_test is not None else 0
            }
        }
        
        metadata_path = artifacts_path / f'metadata_{timestamp}.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Metadata saved to {metadata_path}")
        
        # Save feature list
        if self.feature_names:
            features_path = artifacts_path / f'features_{timestamp}.txt'
            with open(features_path, 'w') as f:
                for feat in self.feature_names:
                    f.write(f"{feat}\n")
            print(f"✓ Features saved to {features_path}")
        
        # Save a "latest" symlink/copy
        latest_model_path = artifacts_path / 'model_latest.joblib'
        latest_metadata_path = artifacts_path / 'metadata_latest.json'
        latest_features_path = artifacts_path / 'features_latest.txt'
        
        joblib.dump(model_data, latest_model_path)
        
        with open(latest_metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        if self.feature_names:
            with open(latest_features_path, 'w') as f:
                for feat in self.feature_names:
                    f.write(f"{feat}\n")
        
        print(f"✓ Latest model artifacts updated")
        
        return model_path
    
    def load_model(self, filepath='artifacts/model_latest.joblib'):
        """
        Load trained model from disk
        
        Args:
            filepath: Path to model artifact (default: latest)
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Load model artifact
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.calibrated_model = model_data.get('calibrated_model')
        self.feature_names = model_data['feature_names']
        self.best_threshold = model_data.get('best_threshold', 0.5)
        self.metrics = model_data.get('metrics', {})
        self.C_FN = model_data.get('C_FN')
        self.C_FP = model_data.get('C_FP')
        self.random_state = model_data.get('random_state', 42)
        
        print(f"✓ Model loaded from {filepath}")
        print(f"  Model type: {type(self.model).__name__}")
        print(f"  Features: {len(self.feature_names)}")
        print(f"  Threshold: {self.best_threshold:.3f}")
        
        if self.metrics:
            print(f"  ROC AUC: {self.metrics.get('ROC_AUC', 0):.4f}")
    
    @staticmethod
    def list_saved_models(artifacts_dir='artifacts'):
        """List all saved models with metadata"""
        artifacts_path = Path(artifacts_dir)
        
        if not artifacts_path.exists():
            print(f"No artifacts directory found at {artifacts_path}")
            return pd.DataFrame()
        
        model_files = list(artifacts_path.glob('model_*.joblib'))
        
        if not model_files:
            print("No saved models found")
            return pd.DataFrame()
        
        models_info = []
        
        for model_file in model_files:
            timestamp_str = model_file.stem.replace('model_', '')
            
            # Try to load metadata
            metadata_file = artifacts_path / f'metadata_{timestamp_str}.json'
            
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                
                models_info.append({
                    'Timestamp': timestamp_str,
                    'Model_Type': metadata.get('model_type', 'Unknown'),
                    'ROC_AUC': metadata.get('metrics', {}).get('ROC_AUC', 0),
                    'Threshold': metadata.get('best_threshold', 0.5),
                    'Features': metadata.get('n_features', 0),
                    'Path': str(model_file)
                })
        
        return pd.DataFrame(models_info).sort_values('Timestamp', ascending=False)
    
    def save_model_old(self, filepath):
        """Save trained model to disk (old pickle method - deprecated)"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'calibrated_model': self.calibrated_model,
                'feature_names': self.feature_names,
                'best_threshold': self.best_threshold,
                'metrics': self.metrics
            }, f)
        print(f"✓ Model saved to {filepath}")
    
    def load_model_old(self, filepath):
        """Load trained model from disk (old pickle method - deprecated)"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.calibrated_model = data.get('calibrated_model')
            self.feature_names = data['feature_names']
            self.best_threshold = data.get('best_threshold', 0.5)
            self.metrics = data.get('metrics', {})
        print(f"✓ Model loaded from {filepath}")
    
    def generate_reliability_table(self, X_test=None, y_test=None, n_bins=10):
        """Generate calibration reliability table"""
        if X_test is None:
            X_test = self.X_test
        if y_test is None:
            y_test = self.y_test
        
        model = self.calibrated_model if self.calibrated_model else self.model
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Bin predictions
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_pred_proba, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        reliability_data = []
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                predicted_prob = y_pred_proba[mask].mean()
                actual_freq = y_test[mask].mean()
                count = mask.sum()
                
                reliability_data.append({
                    'Bin': i + 1,
                    'Predicted_Probability': predicted_prob,
                    'Actual_Frequency': actual_freq,
                    'Count': count,
                    'Calibration_Error': abs(predicted_prob - actual_freq)
                })
        
        return pd.DataFrame(reliability_data)


class ModelComparer:
    """Compare multiple models and select the best"""
    
    @staticmethod
    def compare_models(predictors: dict, X_test, y_test):
        """
        Compare multiple trained predictors
        
        predictors: dict of {name: DelayPredictor}
        """
        comparison = []
        
        for name, predictor in predictors.items():
            model = predictor.calibrated_model if predictor.calibrated_model else predictor.model
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba >= 0.5).astype(int)
            
            metrics = {
                'Model': name,
                'ROC_AUC': roc_auc_score(y_test, y_pred_proba),
                'PR_AUC': auc(*precision_recall_curve(y_test, y_pred_proba)[:2][::-1]),
                'F1_Score': f1_score(y_test, y_pred),
                'Brier_Score': brier_score_loss(y_test, y_pred_proba)
            }
            
            comparison.append(metrics)
        
        return pd.DataFrame(comparison).sort_values('ROC_AUC', ascending=False)


class ConformalWrapper:
    """
    Conformal Prediction for High-Confidence Decision Making
    
    Provides uncertainty-aware predictions with abstain mode:
    - "decide": High confidence → auto-action
    - "review": Low confidence → manual review queue
    
    This prevents costly mistakes on uncertain orders.
    """
    
    def __init__(self, val_probs, val_labels, theta_star, coverage=0.9):
        """
        Args:
            val_probs: Calibrated probabilities on validation set
            val_labels: True labels for validation set
            theta_star: Optimal decision threshold from cost curve
            coverage: Target coverage (0.9 = 90% confidence)
        """
        self.theta = theta_star
        self.coverage = coverage
        
        # Nonconformity score = distance from decision boundary
        # Orders far from boundary → high confidence
        # Orders near boundary → low confidence (abstain)
        distances = np.abs(val_probs - self.theta)
        self.epsilon = np.quantile(distances, 1 - coverage)
        
        print(f"🔒 Conformal Wrapper initialized:")
        print(f"  Threshold θ*: {self.theta:.3f}")
        print(f"  Coverage: {coverage*100:.0f}%")
        print(f"  Epsilon: {self.epsilon:.4f}")
        
        # Evaluate on validation set
        decisions, _ = self.decide(val_probs)
        decide_rate = (decisions == "decide").mean()
        review_rate = (decisions == "review").mean()
        
        print(f"  → Auto-decide: {decide_rate*100:.1f}% of orders")
        print(f"  → Manual review: {review_rate*100:.1f}% of orders")
    
    def decide(self, probs):
        """
        Make decisions with confidence gating
        
        Returns:
            decisions: Array of "decide" or "review"
            epsilon: Confidence threshold
        """
        distances = np.abs(probs - self.theta)
        decisions = np.where(distances > self.epsilon, "decide", "review")
        return decisions, self.epsilon
    
    def get_confidence_scores(self, probs):
        """Get normalized confidence scores (0=uncertain, 1=certain)"""
        distances = np.abs(probs - self.theta)
        # Normalize: epsilon=low confidence, 2*epsilon=high confidence
        confidence = np.clip(distances / (2 * self.epsilon), 0, 1)
        return confidence


# ═══════════════════════════════════════════════════════════════
# ADVANCED ML INNOVATIONS
# ═══════════════════════════════════════════════════════════════

class StackedEnsemble:
    """
    🚀 INNOVATION 1: Stacked Ensemble with Meta-Learner
    
    Combines XGBoost, LightGBM, and Random Forest predictions using
    a meta-learner (Logistic Regression) to achieve superior performance.
    
    Architecture:
        Level 0 (Base Models):
            - XGBoost (cost-sensitive)
            - LightGBM (gradient boosting)
            - Random Forest (bagging)
        
        Level 1 (Meta-Learner):
            - Logistic Regression learns optimal weights
            - Uses out-of-fold predictions to avoid overfitting
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.base_models = []
        self.meta_model = None
        self.feature_names = None
        
    def train(self, X_train, y_train, X_val, y_val, C_FN=5000, C_FP=500):
        """Train stacked ensemble"""
        print("\n🚀 Training Stacked Ensemble (XGBoost + LightGBM + RF)...")
        
        # Ensure numeric types
        X_train = X_train.astype('float64')
        X_val = X_val.astype('float64')
        
        # Base Model 1: XGBoost (cost-sensitive)
        print("\n  [1/3] Training XGBoost (cost-sensitive)...")
        scale_pos = max(int(C_FN / max(C_FP, 1)), 1)
        xgb_model = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=7,
            learning_rate=0.05,
            random_state=self.random_state,
            scale_pos_weight=scale_pos,
            eval_metric='logloss',
            use_label_encoder=False
        )
        xgb_model.fit(X_train, y_train)
        print("    ✓ XGBoost trained")
        
        # Base Model 2: LightGBM
        print("  [2/3] Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=7,
            learning_rate=0.05,
            random_state=self.random_state,
            class_weight='balanced',
            verbose=-1
        )
        lgb_model.fit(X_train, y_train)
        print("    ✓ LightGBM trained")
        
        # Base Model 3: Random Forest
        print("  [3/3] Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        print("    ✓ Random Forest trained")
        
        self.base_models = [
            ('XGBoost', xgb_model),
            ('LightGBM', lgb_model),
            ('RandomForest', rf_model)
        ]
        
        # Generate meta-features (base model predictions on validation set)
        print("\n  Generating meta-features...")
        meta_features = []
        for name, model in self.base_models:
            pred_proba = model.predict_proba(X_val)[:, 1]
            meta_features.append(pred_proba)
        
        meta_X = np.column_stack(meta_features)
        
        # Train Meta-Learner
        print("  Training Meta-Learner (Logistic Regression)...")
        self.meta_model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            solver='lbfgs'
        )
        self.meta_model.fit(meta_X, y_val)
        
        # Show meta-learner weights
        meta_weights = self.meta_model.coef_[0]
        print(f"\n  📊 Meta-Learner Weights:")
        for (name, _), weight in zip(self.base_models, meta_weights):
            print(f"    {name:12s}: {weight:+.4f}")
        
        print("  ✅ Stacked Ensemble trained successfully!")
        
        return self
    
    def predict_proba(self, X):
        """Predict probabilities using stacked ensemble"""
        X = X.astype('float64')
        
        # Get base model predictions
        meta_features = []
        for name, model in self.base_models:
            pred_proba = model.predict_proba(X)[:, 1]
            meta_features.append(pred_proba)
        
        meta_X = np.column_stack(meta_features)
        
        # Meta-learner prediction
        return self.meta_model.predict_proba(meta_X)[:, 1]


class AdversarialValidator:
    """
    🚀 INNOVATION 2: Adversarial Validation
    
    Detects train-test distribution shift to identify problematic features.
    
    Method:
        1. Train classifier to distinguish train vs test samples
        2. High AUC → significant distribution shift
        3. Feature importance reveals which features cause shift
    
    Use Case:
        - Identify features that generalize poorly
        - Warn about overfitting risks
        - Guide feature engineering
    """
    
    def __init__(self):
        self.model = None
        self.auc_score = None
        self.feature_importance = None
        
    def validate(self, X_train, X_test):
        """Run adversarial validation"""
        print("\n🔍 Running Adversarial Validation (Train-Test Shift Detection)...")
        
        # Ensure numeric
        X_train = X_train.astype('float64')
        X_test = X_test.astype('float64')
        
        # Create labels: 0=train, 1=test
        y_train_adv = np.zeros(len(X_train))
        y_test_adv = np.ones(len(X_test))
        
        # Combine data
        X_combined = pd.concat([X_train, X_test], axis=0, ignore_index=True)
        y_combined = np.concatenate([y_train_adv, y_test_adv])
        
        # Train adversarial model
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Cross-validation to get AUC
        from sklearn.model_selection import cross_val_score
        cv_scores = cross_val_score(
            self.model, X_combined, y_combined,
            cv=5, scoring='roc_auc'
        )
        self.auc_score = cv_scores.mean()
        
        # Train on full data for feature importance
        self.model.fit(X_combined, y_combined)
        
        # Get feature importance
        if hasattr(X_train, 'columns'):
            feature_names = X_train.columns
        else:
            feature_names = [f'Feature_{i}' for i in range(X_train.shape[1])]
        
        self.feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        # Interpretation
        print(f"\n  📊 Adversarial AUC: {self.auc_score:.4f}")
        if self.auc_score < 0.55:
            print("  ✅ EXCELLENT: Train and test are very similar (low shift)")
        elif self.auc_score < 0.65:
            print("  ✅ GOOD: Moderate similarity (acceptable shift)")
        elif self.auc_score < 0.75:
            print("  ⚠️ WARNING: Noticeable distribution shift detected")
        else:
            print("  ❌ ALERT: Significant distribution shift! Model may not generalize well")
        
        print(f"\n  Top 5 Features Causing Shift:")
        for idx, row in self.feature_importance.head(5).iterrows():
            print(f"    {row['Feature']:30s}: {row['Importance']:.4f}")
        
        return self.auc_score, self.feature_importance


class PseudoLabeler:
    """
    🚀 INNOVATION 3: Pseudo-Labeling (Semi-Supervised Learning)
    
    Uses high-confidence predictions on unlabeled data to expand training set.
    
    Algorithm:
        1. Train initial model on labeled data
        2. Predict on unlabeled data (or test set)
        3. Select high-confidence predictions (p > 0.9 or p < 0.1)
        4. Add pseudo-labeled samples to training set
        5. Retrain model (iteratively)
    
    Benefits:
        - Leverages unlabeled data
        - Improves model robustness
        - Particularly useful when labeled data is limited
    """
    
    def __init__(self, confidence_threshold=0.85):
        self.confidence_threshold = confidence_threshold
        self.pseudo_labels = None
        
    def generate_pseudo_labels(self, model, X_unlabeled):
        """Generate pseudo-labels for unlabeled data"""
        print(f"\n🏷️ Generating Pseudo-Labels (confidence ≥ {self.confidence_threshold})...")
        
        X_unlabeled = X_unlabeled.astype('float64')
        
        # Predict on unlabeled data
        y_pred_proba = model.predict_proba(X_unlabeled)[:, 1]
        
        # Select high-confidence samples
        high_conf_positive = y_pred_proba >= self.confidence_threshold
        high_conf_negative = y_pred_proba <= (1 - self.confidence_threshold)
        high_conf_mask = high_conf_positive | high_conf_negative
        
        # Generate pseudo-labels
        pseudo_labels = (y_pred_proba >= 0.5).astype(int)
        
        # Filter to high-confidence only
        X_pseudo = X_unlabeled[high_conf_mask]
        y_pseudo = pseudo_labels[high_conf_mask]
        
        n_selected = len(X_pseudo)
        n_positive = y_pseudo.sum()
        n_negative = len(y_pseudo) - n_positive
        
        print(f"  📊 Selected {n_selected}/{len(X_unlabeled)} high-confidence samples")
        print(f"    Positive: {n_positive} ({n_positive/n_selected*100:.1f}%)")
        print(f"    Negative: {n_negative} ({n_negative/n_selected*100:.1f}%)")
        
        self.pseudo_labels = (X_pseudo, y_pseudo)
        
        return X_pseudo, y_pseudo
    
    def train_with_pseudo_labels(self, X_train, y_train, X_unlabeled, C_FN=5000, C_FP=500, n_iterations=2):
        """Iteratively train with pseudo-labeling"""
        print(f"\n🔄 Pseudo-Label Training ({n_iterations} iterations)...")
        
        X_train = X_train.astype('float64')
        X_unlabeled = X_unlabeled.astype('float64')
        
        models = []
        
        for iteration in range(n_iterations):
            print(f"\n  Iteration {iteration + 1}/{n_iterations}:")
            
            # Train model
            scale_pos = max(int(C_FN / max(C_FP, 1)), 1)
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42 + iteration,
                scale_pos_weight=scale_pos,
                eval_metric='logloss',
                use_label_encoder=False
            )
            model.fit(X_train, y_train)
            print(f"    ✓ Model trained on {len(X_train)} samples")
            
            # Generate pseudo-labels
            X_pseudo, y_pseudo = self.generate_pseudo_labels(model, X_unlabeled)
            
            # Add pseudo-labels to training set
            if len(X_pseudo) > 0:
                X_train = pd.concat([X_train, X_pseudo], axis=0, ignore_index=True)
                y_train = pd.concat([y_train, pd.Series(y_pseudo)], axis=0, ignore_index=True)
                print(f"    ✓ Training set expanded to {len(X_train)} samples")
            else:
                print(f"    ⚠️ No high-confidence samples found, stopping")
                break
            
            models.append(model)
        
        print(f"\n  ✅ Pseudo-labeling complete!")
        
        return models[-1]  # Return final model


class FeatureInteractionMiner:
    """
    🚀 INNOVATION 4: Automated Feature Interaction Discovery
    
    Systematically discovers high-value feature interactions using:
        - Polynomial features (degree 2)
        - Ratio features (f1/f2)
        - Product features (f1 × f2)
    
    Filters interactions using:
        - Mutual information
        - Feature importance
        - Correlation with target
    
    Example Discoveries:
        - distance_km × traffic_delay_min → total_delay_risk
        - LPI × priority_weight → urgency_score
        - fuel_cost / distance_km → cost_efficiency
    """
    
    def __init__(self, max_interactions=20):
        self.max_interactions = max_interactions
        self.selected_interactions = []
        
    def discover_interactions(self, X, y, feature_names):
        """Discover top feature interactions"""
        print(f"\n🔬 Mining Feature Interactions (top {self.max_interactions})...")
        
        from sklearn.feature_selection import mutual_info_classif
        
        # Convert to numpy
        X_np = X.values if hasattr(X, 'values') else X
        y_np = y.values if hasattr(y, 'values') else y
        
        # Focus on top features only (for speed)
        n_top_features = min(10, X_np.shape[1])
        
        # Get baseline mutual information
        mi_scores = mutual_info_classif(X_np, y_np, random_state=42)
        top_feature_indices = np.argsort(mi_scores)[-n_top_features:]
        
        print(f"  Exploring interactions among top {n_top_features} features...")
        
        interaction_scores = []
        
        # Generate pairwise interactions
        for i in range(len(top_feature_indices)):
            for j in range(i + 1, len(top_feature_indices)):
                idx_i = top_feature_indices[i]
                idx_j = top_feature_indices[j]
                
                f1 = X_np[:, idx_i]
                f2 = X_np[:, idx_j]
                
                # Product interaction
                f_product = f1 * f2
                mi_product = mutual_info_classif(f_product.reshape(-1, 1), y_np, random_state=42)[0]
                
                # Ratio interaction (if denominator safe)
                if np.abs(f2).min() > 1e-6:
                    f_ratio = f1 / (f2 + 1e-6)
                    mi_ratio = mutual_info_classif(f_ratio.reshape(-1, 1), y_np, random_state=42)[0]
                else:
                    mi_ratio = 0
                
                # Store best interaction
                if mi_product > mi_ratio:
                    interaction_scores.append({
                        'Feature_1': feature_names[idx_i],
                        'Feature_2': feature_names[idx_j],
                        'Type': 'product',
                        'MI_Score': mi_product,
                        'Interaction': f_product
                    })
                else:
                    interaction_scores.append({
                        'Feature_1': feature_names[idx_i],
                        'Feature_2': feature_names[idx_j],
                        'Type': 'ratio',
                        'MI_Score': mi_ratio,
                        'Interaction': f_ratio
                    })
        
        # Sort by MI score and select top interactions
        interaction_scores_sorted = sorted(interaction_scores, key=lambda x: x['MI_Score'], reverse=True)
        self.selected_interactions = interaction_scores_sorted[:self.max_interactions]
        
        print(f"\n  🎯 Top {len(self.selected_interactions)} Interactions Discovered:")
        for idx, interaction in enumerate(self.selected_interactions[:5]):
            print(f"    [{idx+1}] {interaction['Feature_1']} {interaction['Type']} {interaction['Feature_2']}")
            print(f"        MI Score: {interaction['MI_Score']:.4f}")
        
        return self.selected_interactions
    
    def add_interactions_to_data(self, X, feature_names):
        """Add discovered interactions to feature matrix"""
        if not self.selected_interactions:
            print("  ⚠️ No interactions discovered yet. Run discover_interactions() first.")
            return X, feature_names
        
        print(f"\n  Adding {len(self.selected_interactions)} interaction features...")
        
        X_np = X.values if hasattr(X, 'values') else X
        X_new = X_np.copy()
        new_feature_names = list(feature_names)
        
        for interaction in self.selected_interactions:
            idx_i = feature_names.index(interaction['Feature_1'])
            idx_j = feature_names.index(interaction['Feature_2'])
            
            f1 = X_np[:, idx_i]
            f2 = X_np[:, idx_j]
            
            if interaction['Type'] == 'product':
                f_new = f1 * f2
                new_name = f"{interaction['Feature_1']}_×_{interaction['Feature_2']}"
            else:  # ratio
                f_new = f1 / (f2 + 1e-6)
                new_name = f"{interaction['Feature_1']}_÷_{interaction['Feature_2']}"
            
            X_new = np.column_stack([X_new, f_new])
            new_feature_names.append(new_name)
        
        print(f"  ✅ Feature matrix expanded: {X_new.shape[1]} features (was {X_np.shape[1]})")
        
        return pd.DataFrame(X_new, columns=new_feature_names), new_feature_names


