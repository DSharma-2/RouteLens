"""
Explainability Module - SHAP-based interpretations
Provides global and per-order explanations for model predictions
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class ExplainabilityEngine:
    """Generate SHAP explanations for delay predictions"""
    
    def __init__(self, model, X_train, feature_names=None):
        """
        model: trained sklearn/xgboost/lightgbm model
        X_train: training data for SHAP background
        feature_names: list of feature names
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names if feature_names else list(X_train.columns)
        self.explainer = None
        self.shap_values = None
        
    def initialize_explainer(self, max_samples=100):
        """Initialize SHAP explainer (TreeExplainer for tree models)"""
        print("🔍 Initializing SHAP explainer...")
        
        # Ensure X_train is numeric (convert object columns)
        X_train_numeric = self.X_train.copy()
        for col in X_train_numeric.columns:
            if X_train_numeric[col].dtype == 'object':
                X_train_numeric[col] = pd.to_numeric(X_train_numeric[col], errors='coerce')
        X_train_numeric = X_train_numeric.fillna(0).astype('float64')
        
        try:
            # For tree-based models, use TreeExplainer (feature names passed during shap_values call)
            self.explainer = shap.TreeExplainer(self.model)
            print("  ✓ Using TreeExplainer (optimized for tree models)")
        except Exception as e:
            # Fallback to KernelExplainer with wrapper function to avoid feature_names_in_ error
            print(f"  TreeExplainer failed ({str(e)[:50]}...), using KernelExplainer (slower)")
            background = shap.sample(X_train_numeric, min(max_samples, len(X_train_numeric)))
            
            # Create wrapper function to avoid XGBoost 2.0 compatibility issues
            def model_predict_wrapper(X):
                """Wrapper that handles both numpy arrays and DataFrames"""
                if not isinstance(X, pd.DataFrame):
                    X = pd.DataFrame(X, columns=self.feature_names)
                # Ensure numeric types
                for col in X.columns:
                    if X[col].dtype == 'object':
                        X[col] = pd.to_numeric(X[col], errors='coerce')
                X = X.fillna(0).astype('float64')
                return self.model.predict_proba(X)[:, 1]  # Return only positive class probabilities
            
            self.explainer = shap.KernelExplainer(
                model_predict_wrapper,
                background
            )
            print("  ✓ KernelExplainer initialized with wrapper")
        
        return self.explainer
    
    def compute_shap_values(self, X_test):
        """Compute SHAP values for test set"""
        print("💡 Computing SHAP values...")
        
        if self.explainer is None:
            self.initialize_explainer()
        
        try:
            # Ensure X_test is a DataFrame with proper column names and numeric types
            if not isinstance(X_test, pd.DataFrame):
                X_test = pd.DataFrame(X_test, columns=self.feature_names)
            
            # Convert all object columns to numeric (critical for XGBoost)
            for col in X_test.columns:
                if X_test[col].dtype == 'object':
                    X_test[col] = pd.to_numeric(X_test[col], errors='coerce')
            
            # Fill NaN and ensure float64
            X_test = X_test.fillna(0).astype('float64')
            
            # Limit samples for KernelExplainer to avoid index overflow
            if hasattr(self.explainer, '__class__') and 'KernelExplainer' in str(self.explainer.__class__):
                # KernelExplainer is slow and can overflow - limit to 50 samples
                sample_size = min(50, len(X_test))
                X_test_sample = X_test.sample(n=sample_size, random_state=42) if len(X_test) > sample_size else X_test
                print(f"  Using KernelExplainer on {len(X_test_sample)} samples (out of {len(X_test)})")
                self.shap_values_full = None  # Mark that we only have partial SHAP
                X_test = X_test_sample
            
            # For TreeExplainer - compute SHAP values
            self.shap_values = self.explainer.shap_values(X_test)
            
            # If binary classification returns list, get positive class
            if isinstance(self.shap_values, list):
                self.shap_values = self.shap_values[1]
            
            print("  ✓ SHAP values computed successfully")
        except Exception as e:
            print(f"  ✗ SHAP computation failed: {e}")
            import traceback
            traceback.print_exc()
            self.shap_values = None
        
        return self.shap_values
    
    def get_global_feature_importance(self, X_test=None, top_n=15):
        """
        Get global feature importance using mean absolute SHAP values
        
        Returns DataFrame with features and importance scores
        """
        if self.shap_values is None:
            if X_test is not None:
                self.compute_shap_values(X_test)
            else:
                raise ValueError("Must compute SHAP values first or provide X_test")
        
        # Mean absolute SHAP value per feature
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean_Abs_SHAP': mean_abs_shap
        }).sort_values('Mean_Abs_SHAP', ascending=False).head(top_n)
        
        return importance_df
    
    def get_order_explanation(self, X_sample, order_idx=0, top_n=5):
        """
        Get top-N reason codes for a specific order
        
        X_sample: DataFrame or array with order features
        order_idx: index of order to explain
        top_n: number of top features to return
        
        Returns dict with feature contributions
        """
        if self.explainer is None:
            self.initialize_explainer()
        
        # Ensure X_sample is 2D
        if len(X_sample.shape) == 1:
            X_sample = X_sample.reshape(1, -1)
        elif isinstance(X_sample, pd.Series):
            X_sample = X_sample.values.reshape(1, -1)
        elif isinstance(X_sample, pd.DataFrame):
            X_sample = X_sample.iloc[order_idx:order_idx+1]
        
        # Compute SHAP for this order
        try:
            shap_vals = self.explainer.shap_values(X_sample)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]  # Positive class
            
            # Get feature contributions
            if len(shap_vals.shape) > 1:
                shap_vals = shap_vals[0]
            
            # Sort by absolute contribution
            feature_contribs = list(zip(self.feature_names, shap_vals))
            feature_contribs_sorted = sorted(feature_contribs, 
                                            key=lambda x: abs(x[1]), 
                                            reverse=True)
            
            # Format top reasons
            reasons = []
            for i, (feature, contrib) in enumerate(feature_contribs_sorted[:top_n]):
                direction = "increases" if contrib > 0 else "decreases"
                reasons.append({
                    'rank': i + 1,
                    'feature': feature,
                    'contribution': contrib,
                    'direction': direction,
                    'description': f"{feature} {direction} delay risk (SHAP: {contrib:.3f})"
                })
            
            return reasons
        
        except Exception as e:
            print(f"Error computing SHAP for order: {e}")
            return []
    
    def generate_reason_codes(self, X_test, predictions_df):
        """
        Generate human-readable reason codes for all predictions
        
        X_test: test features
        predictions_df: DataFrame with Order_ID and delay_probability
        
        Returns DataFrame with Order_ID and top 3 reasons
        """
        print("📝 Generating reason codes for all orders...")
        
        if self.shap_values is None:
            self.compute_shap_values(X_test)
        
        reason_codes = []
        
        for i in range(len(X_test)):
            reasons = self.get_order_explanation(X_test, order_idx=i, top_n=3)
            
            reason_text = "; ".join([r['description'] for r in reasons])
            
            reason_codes.append({
                'Order_ID': predictions_df.iloc[i]['Order_ID'] if 'Order_ID' in predictions_df.columns else f'Order_{i}',
                'Reason_Code_1': reasons[0]['feature'] if len(reasons) > 0 else 'N/A',
                'Reason_Code_2': reasons[1]['feature'] if len(reasons) > 1 else 'N/A',
                'Reason_Code_3': reasons[2]['feature'] if len(reasons) > 2 else 'N/A',
                'Reason_Text': reason_text
            })
        
        print(f"  ✓ Generated reason codes for {len(reason_codes)} orders")
        
        return pd.DataFrame(reason_codes)
    
    def plot_global_importance(self, X_test=None, top_n=15, figsize=(10, 6)):
        """Plot global feature importance bar chart"""
        importance_df = self.get_global_feature_importance(X_test, top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(importance_df['Feature'], importance_df['Mean_Abs_SHAP'])
        ax.set_xlabel('Mean |SHAP Value|')
        ax.set_title(f'Top {top_n} Features by Global Importance')
        ax.invert_yaxis()
        plt.tight_layout()
        
        return fig
    
    def plot_waterfall_for_order(self, X_sample, order_idx=0, max_display=10):
        """
        Generate SHAP waterfall plot for a single order
        
        Note: Requires shap >= 0.40 for waterfall plots
        """
        if self.explainer is None:
            self.initialize_explainer()
        
        try:
            # Ensure correct shape
            if isinstance(X_sample, pd.DataFrame):
                X_row = X_sample.iloc[order_idx:order_idx+1]
            else:
                X_row = X_sample[order_idx:order_idx+1]
            
            shap_vals = self.explainer.shap_values(X_row)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            
            # Create Explanation object for waterfall
            base_value = self.explainer.expected_value
            if isinstance(base_value, list):
                base_value = base_value[1]
            
            explanation = shap.Explanation(
                values=shap_vals[0],
                base_values=base_value,
                data=X_row.values[0] if hasattr(X_row, 'values') else X_row[0],
                feature_names=self.feature_names
            )
            
            fig = plt.figure(figsize=(10, 6))
            shap.plots.waterfall(explanation, max_display=max_display, show=False)
            plt.tight_layout()
            
            return fig
        
        except Exception as e:
            print(f"Error creating waterfall plot: {e}")
            return None
    
    def create_summary_plot(self, X_test, plot_type='bar', max_display=15):
        """
        Create SHAP summary plot
        
        plot_type: 'bar' or 'dot'
        """
        if self.shap_values is None:
            self.compute_shap_values(X_test)
        
        fig = plt.figure(figsize=(10, 8))
        
        try:
            if plot_type == 'bar':
                shap.summary_plot(self.shap_values, X_test, 
                                 feature_names=self.feature_names,
                                 plot_type='bar', max_display=max_display,
                                 show=False)
            else:
                shap.summary_plot(self.shap_values, X_test,
                                 feature_names=self.feature_names,
                                 max_display=max_display,
                                 show=False)
        except Exception as e:
            print(f"Error creating summary plot: {e}")
            plt.close(fig)
            return None
        
        plt.tight_layout()
        return fig
    
    def create_dependence_plot(self, feature_name, X_test, interaction_index='auto'):
        """Create SHAP dependence plot for a specific feature"""
        if self.shap_values is None:
            self.compute_shap_values(X_test)
        
        if feature_name not in self.feature_names:
            print(f"Feature {feature_name} not found")
            return None
        
        feature_idx = self.feature_names.index(feature_name)
        
        fig = plt.figure(figsize=(10, 6))
        
        try:
            shap.dependence_plot(feature_idx, self.shap_values, X_test,
                                feature_names=self.feature_names,
                                interaction_index=interaction_index,
                                show=False)
        except Exception as e:
            print(f"Error creating dependence plot: {e}")
            plt.close(fig)
            return None
        
        plt.tight_layout()
        return fig
    
    def get_dependence_data(self, feature_name, X_test):
        """
        Get data for SHAP dependence plot (for custom plotting)
        
        Returns:
            dict with 'feature_values', 'shap_values', 'feature_name'
        """
        if self.shap_values is None:
            self.compute_shap_values(X_test)
        
        if feature_name not in self.feature_names:
            print(f"Feature {feature_name} not found in {self.feature_names[:5]}...")
            return None
        
        try:
            feature_idx = self.feature_names.index(feature_name)
            
            # Get feature values
            if isinstance(X_test, pd.DataFrame):
                feature_values = X_test[feature_name].values
            else:
                feature_values = X_test[:, feature_idx]
            
            # Get SHAP values for this feature
            shap_values_feature = self.shap_values[:, feature_idx]
            
            return {
                'feature_values': feature_values,
                'shap_values': shap_values_feature,
                'feature_name': feature_name
            }
        except Exception as e:
            print(f"Error extracting dependence data for {feature_name}: {e}")
            return None


def generate_simple_reason_codes(X_test, feature_names, delay_proba, threshold=0.5, top_n=3):
    """
    Simple rule-based reason codes without SHAP (fallback)
    
    Identifies top features with highest values for at-risk orders
    """
    reasons_list = []
    
    for i in range(len(X_test)):
        if delay_proba[i] >= threshold:
            # Get feature values for this order
            if isinstance(X_test, pd.DataFrame):
                feature_values = X_test.iloc[i]
            else:
                feature_values = X_test[i]
            
            # Sort by absolute value
            top_features = np.argsort(-np.abs(feature_values))[:top_n]
            
            reasons = [feature_names[idx] for idx in top_features]
        else:
            reasons = ['Low risk', 'N/A', 'N/A']
        
        reasons_list.append({
            'Order_Index': i,
            'Reason_1': reasons[0] if len(reasons) > 0 else 'N/A',
            'Reason_2': reasons[1] if len(reasons) > 1 else 'N/A',
            'Reason_3': reasons[2] if len(reasons) > 2 else 'N/A'
        })
    
    return pd.DataFrame(reasons_list)
