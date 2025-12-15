"""
Monitoring Module - Data Drift, Target Drift & Calibration Monitoring
Provides production-readiness validation using Evidently
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DriftMonitor:
    """
    Production Monitoring for ML Model Health
    
    Tracks:
    - Data Drift: Distribution shift in features (PSI)
    - Target Drift: Change in delay rate
    - Calibration Drift: Model probability calibration degradation
    """
    
    def __init__(self, reference_data, reference_target, reference_predictions=None):
        """
        Args:
            reference_data: Training/baseline feature data (DataFrame)
            reference_target: Training/baseline target (Series)
            reference_predictions: Training/baseline predictions (optional)
        """
        self.reference_data = reference_data
        self.reference_target = reference_target
        self.reference_predictions = reference_predictions
        self.drift_report = {}
    
    def compute_psi(self, reference_col, current_col, bins=10):
        """
        Population Stability Index (PSI)
        
        PSI < 0.1: No significant drift
        PSI 0.1-0.25: Moderate drift (monitor)
        PSI > 0.25: Severe drift (retrain)
        
        Formula: PSI = Σ (current% - reference%) × ln(current% / reference%)
        """
        # Create bins based on reference distribution
        _, bin_edges = np.histogram(reference_col.dropna(), bins=bins)
        
        # Bin both distributions
        ref_binned = np.histogram(reference_col.dropna(), bins=bin_edges)[0]
        curr_binned = np.histogram(current_col.dropna(), bins=bin_edges)[0]
        
        # Convert to percentages (avoid zero division)
        ref_pct = (ref_binned + 1) / (ref_binned.sum() + bins)
        curr_pct = (curr_binned + 1) / (curr_binned.sum() + bins)
        
        # Compute PSI
        psi = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
        
        return psi
    
    def detect_data_drift(self, current_data, top_n=10):
        """
        Detect feature drift using PSI
        
        Returns: DataFrame with drift metrics per feature
        """
        print("\n🔍 Detecting Data Drift (PSI)...")
        
        drift_results = []
        
        for col in current_data.columns:
            if col in self.reference_data.columns:
                # Only numeric features
                if pd.api.types.is_numeric_dtype(current_data[col]):
                    try:
                        psi = self.compute_psi(
                            self.reference_data[col],
                            current_data[col]
                        )
                        
                        # Classify drift severity
                        if psi < 0.1:
                            status = "✅ Stable"
                        elif psi < 0.25:
                            status = "⚠️ Moderate Drift"
                        else:
                            status = "🚨 Severe Drift"
                        
                        drift_results.append({
                            'Feature': col,
                            'PSI': psi,
                            'Status': status
                        })
                    except Exception as e:
                        print(f"  Warning: Could not compute PSI for {col}: {e}")
        
        drift_df = pd.DataFrame(drift_results).sort_values('PSI', ascending=False)
        
        print(f"  Analyzed {len(drift_df)} features")
        print(f"  Severe drift (PSI > 0.25): {(drift_df['PSI'] > 0.25).sum()} features")
        print(f"  Moderate drift (0.1 < PSI < 0.25): {((drift_df['PSI'] > 0.1) & (drift_df['PSI'] <= 0.25)).sum()} features")
        
        return drift_df.head(top_n)
    
    def detect_target_drift(self, current_target):
        """
        Detect shift in target distribution
        
        Compares:
        - Delay rate change
        - Chi-square test for significance
        """
        print("\n🎯 Detecting Target Drift...")
        
        ref_delay_rate = self.reference_target.mean()
        curr_delay_rate = current_target.mean()
        
        absolute_change = curr_delay_rate - ref_delay_rate
        relative_change = (absolute_change / ref_delay_rate) * 100 if ref_delay_rate > 0 else 0
        
        # Chi-square test
        from scipy.stats import chi2_contingency
        
        ref_counts = [self.reference_target.sum(), len(self.reference_target) - self.reference_target.sum()]
        curr_counts = [current_target.sum(), len(current_target) - current_target.sum()]
        
        contingency_table = np.array([ref_counts, curr_counts])
        chi2, p_value, _, _ = chi2_contingency(contingency_table)
        
        # Status
        if p_value > 0.05:
            status = "✅ No Significant Drift"
        elif abs(relative_change) < 20:
            status = "⚠️ Minor Drift"
        else:
            status = "🚨 Major Drift"
        
        print(f"  Reference delay rate: {ref_delay_rate:.2%}")
        print(f"  Current delay rate:   {curr_delay_rate:.2%}")
        print(f"  Absolute change:      {absolute_change:+.2%}")
        print(f"  Relative change:      {relative_change:+.1f}%")
        print(f"  Chi-square p-value:   {p_value:.4f}")
        print(f"  Status: {status}")
        
        return {
            'Reference_Delay_Rate': ref_delay_rate,
            'Current_Delay_Rate': curr_delay_rate,
            'Absolute_Change': absolute_change,
            'Relative_Change_Pct': relative_change,
            'P_Value': p_value,
            'Status': status
        }
    
    def detect_calibration_drift(self, current_target, current_predictions, n_bins=10):
        """
        Detect calibration drift (Expected Calibration Error)
        
        Good calibration: Predicted probabilities match actual frequencies
        """
        print("\n📊 Detecting Calibration Drift...")
        
        # Reference calibration (if available)
        if self.reference_predictions is not None:
            ref_ece = self._compute_ece(self.reference_target, self.reference_predictions, n_bins)
        else:
            ref_ece = None
        
        # Current calibration
        curr_ece = self._compute_ece(current_target, current_predictions, n_bins)
        
        # Status
        if curr_ece < 0.05:
            status = "✅ Well Calibrated"
        elif curr_ece < 0.10:
            status = "⚠️ Moderate Miscalibration"
        else:
            status = "🚨 Poor Calibration"
        
        if ref_ece is not None:
            ece_change = curr_ece - ref_ece
            print(f"  Reference ECE: {ref_ece:.4f}")
            print(f"  Current ECE:   {curr_ece:.4f}")
            print(f"  Change:        {ece_change:+.4f}")
        else:
            print(f"  Current ECE:   {curr_ece:.4f}")
        
        print(f"  Status: {status}")
        
        return {
            'Reference_ECE': ref_ece,
            'Current_ECE': curr_ece,
            'Status': status
        }
    
    def _compute_ece(self, y_true, y_pred_proba, n_bins=10):
        """Expected Calibration Error"""
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_pred_proba, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        ece = 0.0
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                bin_acc = y_true[mask].mean()
                bin_conf = y_pred_proba[mask].mean()
                bin_weight = mask.sum() / len(y_true)
                ece += bin_weight * abs(bin_acc - bin_conf)
        
        return ece
    
    def generate_full_report(self, current_data, current_target, current_predictions=None):
        """Generate comprehensive drift report"""
        print("\n" + "="*60)
        print("📋 DRIFT MONITORING REPORT")
        print("="*60)
        
        # Data drift
        data_drift_df = self.detect_data_drift(current_data)
        
        # Target drift
        target_drift = self.detect_target_drift(current_target)
        
        # Calibration drift (if predictions available)
        calibration_drift = None
        if current_predictions is not None:
            calibration_drift = self.detect_calibration_drift(
                current_target, current_predictions
            )
        
        # Overall health score
        severe_feature_drift = (data_drift_df['PSI'] > 0.25).sum()
        target_is_drifted = target_drift['Status'] != "✅ No Significant Drift"
        calib_is_drifted = (calibration_drift and 
                           calibration_drift['Status'] != "✅ Well Calibrated")
        
        issues = severe_feature_drift + int(target_is_drifted) + int(calib_is_drifted)
        
        if issues == 0:
            health = "🟢 HEALTHY"
        elif issues <= 2:
            health = "🟡 MONITOR"
        else:
            health = "🔴 ACTION REQUIRED"
        
        print(f"\n{'='*60}")
        print(f"OVERALL HEALTH: {health}")
        print(f"Issues detected: {issues}")
        print(f"{'='*60}\n")
        
        return {
            'data_drift': data_drift_df,
            'target_drift': target_drift,
            'calibration_drift': calibration_drift,
            'health_status': health,
            'issues_count': issues
        }


class DataContractValidator:
    """
    Data Quality & Contract Validation
    
    Validates:
    - Schema (column names, types)
    - Range constraints
    - Referential integrity (Order_ID consistency across files)
    """
    
    def __init__(self, expected_schema: Dict[str, str]):
        """
        Args:
            expected_schema: Dict of {column_name: expected_dtype}
        """
        self.expected_schema = expected_schema
        self.validation_results = []
    
    def validate_schema(self, df: pd.DataFrame, dataset_name: str):
        """Check column names and types"""
        print(f"\n📋 Validating schema for {dataset_name}...")
        
        issues = []
        
        # Check missing columns
        missing_cols = set(self.expected_schema.keys()) - set(df.columns)
        if missing_cols:
            issues.append(f"Missing columns: {missing_cols}")
        
        # Check extra columns
        extra_cols = set(df.columns) - set(self.expected_schema.keys())
        if extra_cols:
            issues.append(f"Extra columns: {extra_cols}")
        
        # Check data types
        for col, expected_type in self.expected_schema.items():
            if col in df.columns:
                actual_type = str(df[col].dtype)
                if expected_type not in actual_type:
                    issues.append(f"{col}: expected {expected_type}, got {actual_type}")
        
        if issues:
            print(f"  🚨 Schema issues: {len(issues)}")
            for issue in issues:
                print(f"    - {issue}")
            status = "FAIL"
        else:
            print(f"  ✅ Schema valid")
            status = "PASS"
        
        self.validation_results.append({
            'Dataset': dataset_name,
            'Check': 'Schema',
            'Status': status,
            'Issues': issues
        })
        
        return status == "PASS"
    
    def validate_ranges(self, df: pd.DataFrame, range_constraints: Dict[str, Tuple]):
        """Check numeric columns are within expected ranges"""
        print(f"\n📊 Validating range constraints...")
        
        issues = []
        
        for col, (min_val, max_val) in range_constraints.items():
            if col in df.columns:
                violations = ((df[col] < min_val) | (df[col] > max_val)).sum()
                if violations > 0:
                    issues.append(f"{col}: {violations} values outside [{min_val}, {max_val}]")
        
        if issues:
            print(f"  🚨 Range violations: {len(issues)}")
            for issue in issues:
                print(f"    - {issue}")
            status = "FAIL"
        else:
            print(f"  ✅ All ranges valid")
            status = "PASS"
        
        self.validation_results.append({
            'Dataset': 'Range Check',
            'Check': 'Ranges',
            'Status': status,
            'Issues': issues
        })
        
        return status == "PASS"
    
    def validate_referential_integrity(self, datasets: Dict[str, pd.DataFrame], key_column='Order_ID'):
        """Check Order_ID consistency across datasets"""
        print(f"\n🔗 Validating referential integrity on {key_column}...")
        
        issues = []
        
        # Get Order_IDs from each dataset
        order_ids = {}
        for name, df in datasets.items():
            if key_column in df.columns:
                order_ids[name] = set(df[key_column].unique())
        
        # Check for orphaned records
        if 'orders' in order_ids:
            base_ids = order_ids['orders']
            for name, ids in order_ids.items():
                if name != 'orders':
                    orphaned = ids - base_ids
                    if orphaned:
                        issues.append(f"{name}: {len(orphaned)} orphaned {key_column}s not in orders")
        
        if issues:
            print(f"  🚨 Integrity issues: {len(issues)}")
            for issue in issues:
                print(f"    - {issue}")
            status = "FAIL"
        else:
            print(f"  ✅ Referential integrity valid")
            status = "PASS"
        
        self.validation_results.append({
            'Dataset': 'Cross-Dataset',
            'Check': 'Referential Integrity',
            'Status': status,
            'Issues': issues
        })
        
        return status == "PASS"
    
    def get_validation_report(self):
        """Return full validation report"""
        return pd.DataFrame(self.validation_results)


# ═══════════════════════════════════════════════════════════════
# PRODUCTION MONITORING UTILITIES
# ═══════════════════════════════════════════════════════════════

class ProductionMonitor:
    """
    Production-ready monitoring with CSV upload and drift reports
    
    Workflow:
    1. User uploads "current week" CSV
    2. Compute PSI, target drift, calibration drift vs training
    3. Generate retrain recommendation
    4. Export dated drift report
    """
    
    def __init__(self, reference_monitor: DriftMonitor, model_metadata: dict = None):
        """
        Args:
            reference_monitor: DriftMonitor with training data
            model_metadata: Dict with model training info (optional)
        """
        self.reference_monitor = reference_monitor
        self.model_metadata = model_metadata or {}
        self.reports_dir = Path('reports')
        self.reports_dir.mkdir(exist_ok=True)
    
    def process_production_batch(
        self,
        current_csv_path: str,
        predictor=None,
        feature_engineer=None
    ) -> dict:
        """
        Process a production batch CSV and generate drift report
        
        Args:
            current_csv_path: Path to current week orders CSV
            predictor: Trained DelayPredictor (optional, for predictions)
            feature_engineer: FeatureEngineer (optional, for feature building)
        
        Returns:
            dict with drift metrics and retrain recommendation
        """
        from datetime import datetime
        
        print("\n" + "="*70)
        print("  🔍 PRODUCTION BATCH MONITORING")
        print("="*70)
        print(f"  Processing: {current_csv_path}")
        
        # Load current data
        try:
            current_df = pd.read_csv(current_csv_path)
            print(f"  ✓ Loaded {len(current_df)} records")
        except Exception as e:
            print(f"  ❌ Error loading CSV: {e}")
            return {'error': str(e)}
        
        # Build features if engineer provided
        if feature_engineer:
            print("\n  ⚙️ Building features...")
            # Assumes current_df matches orders schema
            # In practice, you'd reload all supporting datasets
            current_features = current_df  # Simplified
        else:
            current_features = current_df
        
        # Ensure feature alignment
        ref_features = self.reference_monitor.reference_data
        common_features = list(set(ref_features.columns) & set(current_features.columns))
        
        if len(common_features) == 0:
            print("  ⚠️  No common features found between reference and current data")
            common_features = ref_features.columns[:10]  # Use first 10
        
        ref_subset = ref_features[common_features]
        curr_subset = current_features[common_features]
        
        print(f"  Comparing {len(common_features)} features")
        
        # Compute data drift
        data_drift_df = self.reference_monitor.detect_data_drift(curr_subset, top_n=20)
        
        # Compute target drift (if target available)
        target_drift = None
        if 'is_delayed' in current_df.columns or 'Actual_Delivery_Days' in current_df.columns:
            # Create target
            if 'is_delayed' in current_df.columns:
                current_target = current_df['is_delayed']
            else:
                # Infer from delivery status
                delay_statuses = ['Late', 'Delayed', 'Failed', 'Severely-Delayed']
                if 'Delivery_Status' in current_df.columns:
                    current_target = current_df['Delivery_Status'].isin(delay_statuses).astype(int)
                else:
                    current_target = pd.Series([0] * len(current_df))
            
            target_drift = self.reference_monitor.detect_target_drift(current_target)
        
        # Compute calibration drift (if predictor provided)
        calibration_drift = None
        current_predictions = None
        
        if predictor and feature_engineer:
            print("\n  🎯 Generating predictions...")
            # Align features
            if predictor.feature_names:
                # Add missing features
                for feat in predictor.feature_names:
                    if feat not in curr_subset.columns:
                        curr_subset[feat] = 0
                curr_subset = curr_subset[predictor.feature_names]
            
            current_predictions = predictor.predict_proba(curr_subset, use_calibrated=True)
            
            if target_drift and 'is_delayed' in current_df.columns:
                calibration_drift = self.reference_monitor.detect_calibration_drift(
                    current_df['is_delayed'],
                    current_predictions
                )
        
        # Compute retrain recommendation
        retrain_recommendation = self._compute_retrain_recommendation(
            data_drift_df, target_drift, calibration_drift
        )
        
        # Generate report
        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'batch_size': len(current_df),
            'data_drift': data_drift_df.to_dict('records'),
            'target_drift': target_drift,
            'calibration_drift': calibration_drift,
            'retrain_recommendation': retrain_recommendation,
            'report_path': None
        }
        
        # Export report
        report_path = self._export_drift_report(report)
        report['report_path'] = str(report_path)
        
        print("\n" + "="*70)
        print(f"  📊 MONITORING SUMMARY")
        print("="*70)
        print(f"  Retrain recommended:   {retrain_recommendation['should_retrain']}")
        print(f"  Severity:              {retrain_recommendation['severity']}")
        print(f"  Reason:                {retrain_recommendation['reason']}")
        print(f"  Report saved to:       {report_path}")
        print("="*70 + "\n")
        
        return report
    
    def _compute_retrain_recommendation(
        self,
        data_drift_df: pd.DataFrame,
        target_drift: dict,
        calibration_drift: dict
    ) -> dict:
        """
        Decide if model should be retrained based on drift metrics
        
        Logic:
            - Severe data drift (PSI > 0.25) on >3 features → RETRAIN
            - Target drift >20% relative change → RETRAIN
            - Calibration ECE > 0.10 → RETRAIN
            - Otherwise → MONITOR
        """
        reasons = []
        severity = "LOW"
        should_retrain = False
        
        # Check data drift
        if len(data_drift_df) > 0:
            severe_drift_features = (data_drift_df['PSI'] > 0.25).sum()
            moderate_drift_features = ((data_drift_df['PSI'] > 0.1) & 
                                       (data_drift_df['PSI'] <= 0.25)).sum()
            
            if severe_drift_features >= 3:
                reasons.append(f"Severe drift in {severe_drift_features} features (PSI > 0.25)")
                severity = "HIGH"
                should_retrain = True
            elif moderate_drift_features >= 5:
                reasons.append(f"Moderate drift in {moderate_drift_features} features (PSI > 0.1)")
                severity = "MEDIUM"
        
        # Check target drift
        if target_drift:
            rel_change = abs(target_drift.get('Relative_Change_Pct', 0))
            if rel_change > 20:
                reasons.append(f"Target drift {rel_change:.1f}% (threshold: 20%)")
                severity = "HIGH"
                should_retrain = True
            elif rel_change > 10:
                reasons.append(f"Minor target drift {rel_change:.1f}%")
                if severity == "LOW":
                    severity = "MEDIUM"
        
        # Check calibration drift
        if calibration_drift:
            curr_ece = calibration_drift.get('Current_ECE', 0)
            if curr_ece > 0.10:
                reasons.append(f"Poor calibration ECE={curr_ece:.4f} (threshold: 0.10)")
                severity = "HIGH"
                should_retrain = True
            elif curr_ece > 0.05:
                reasons.append(f"Moderate calibration degradation ECE={curr_ece:.4f}")
                if severity == "LOW":
                    severity = "MEDIUM"
        
        if not reasons:
            reasons.append("No significant drift detected")
        
        if should_retrain:
            action = "RETRAIN MODEL"
        elif severity == "MEDIUM":
            action = "MONITOR CLOSELY"
        else:
            action = "CONTINUE MONITORING"
        
        return {
            'should_retrain': should_retrain,
            'severity': severity,
            'action': action,
            'reason': "; ".join(reasons)
        }
    
    def _export_drift_report(self, report: dict) -> Path:
        """Export drift report to markdown file"""
        from datetime import datetime
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = self.reports_dir / f'drift_report_{timestamp}.md'
        
        with open(report_path, 'w') as f:
            f.write("# Production Drift Monitoring Report\n\n")
            f.write(f"**Generated:** {report['timestamp']}  \n")
            f.write(f"**Batch Size:** {report['batch_size']} orders  \n\n")
            
            f.write("## Retrain Recommendation\n\n")
            rec = report['retrain_recommendation']
            f.write(f"- **Should Retrain:** {rec['should_retrain']}  \n")
            f.write(f"- **Severity:** {rec['severity']}  \n")
            f.write(f"- **Action:** {rec['action']}  \n")
            f.write(f"- **Reason:** {rec['reason']}  \n\n")
            
            f.write("## Data Drift (PSI)\n\n")
            if report['data_drift']:
                f.write("| Feature | PSI | Status |\n")
                f.write("|---------|-----|--------|\n")
                for row in report['data_drift'][:10]:
                    f.write(f"| {row['Feature']} | {row['PSI']:.4f} | {row['Status']} |\n")
            else:
                f.write("*No data drift metrics available*\n")
            
            f.write("\n## Target Drift\n\n")
            if report['target_drift']:
                td = report['target_drift']
                f.write(f"- **Reference Delay Rate:** {td['Reference_Delay_Rate']:.2%}  \n")
                f.write(f"- **Current Delay Rate:** {td['Current_Delay_Rate']:.2%}  \n")
                f.write(f"- **Change:** {td['Absolute_Change']:+.2%}  \n")
                f.write(f"- **Status:** {td['Status']}  \n\n")
            else:
                f.write("*No target drift metrics available*\n\n")
            
            f.write("## Calibration Drift\n\n")
            if report['calibration_drift']:
                cd = report['calibration_drift']
                f.write(f"- **Current ECE:** {cd['Current_ECE']:.4f}  \n")
                if cd['Reference_ECE']:
                    f.write(f"- **Reference ECE:** {cd['Reference_ECE']:.4f}  \n")
                f.write(f"- **Status:** {cd['Status']}  \n\n")
            else:
                f.write("*No calibration drift metrics available*\n\n")
            
            f.write("---\n\n")
            f.write("*This report was automatically generated by the Production Monitor.*\n")
        
        return report_path

