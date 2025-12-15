"""
Prescription Module - Advanced Action Recommendation Engine
Uses data-driven optimization to recommend carrier swap, route optimization, or vehicle reassignment
Includes machine learning-based action selection and constrained optimization
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

try:
    from ortools.linear_solver import pywraplp
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False
    print("⚠️  OR-Tools not installed. Optimization features will be disabled.")
    print("   Install with: pip install ortools")


class PrescriptionEngine:
    """Advanced data-driven prescription engine with ML-based action selection"""
    
    def __init__(self, mmt: pd.DataFrame):
        """
        mmt: Master Modelling Table with all features
        """
        self.mmt = mmt
        print(f"\n🔧 Building prescription profiles from {len(mmt)} orders...")
        print(f"  MMT columns ({len(mmt.columns)}): {list(mmt.columns)[:15]}...")
        
        self.carrier_profiles = self._build_carrier_profiles()
        print(f"  ✓ Built {len(self.carrier_profiles)} carrier profiles")
        if len(self.carrier_profiles) > 0:
            print(f"    Carrier columns: {list(self.carrier_profiles.columns)}")
        
        self.route_profiles = self._build_route_profiles()
        print(f"  ✓ Built {len(self.route_profiles)} route profiles")
        if len(self.route_profiles) > 0:
            print(f"    Route columns: {list(self.route_profiles.columns)}")
        
        self.vehicle_profiles = self._build_vehicle_profiles()
        print(f"  ✓ Built {len(self.vehicle_profiles)} vehicle profiles")
        if len(self.vehicle_profiles) > 0:
            print(f"    Vehicle columns: {list(self.vehicle_profiles.columns)}")
        
        self.action_model = self._train_action_selector()
        
    def _build_carrier_profiles(self):
        """Build comprehensive carrier performance profiles from actual data"""
        if 'Carrier' not in self.mmt.columns:
            return pd.DataFrame()
        
        # Check which columns exist to avoid KeyErrors
        agg_dict = {}
        
        # Add CRI if available
        if 'CRI' in self.mmt.columns:
            agg_dict['CRI'] = ['mean', 'std', 'count']
        
        # Add late rate if available
        if 'carrier_late_rate_30d' in self.mmt.columns:
            agg_dict['carrier_late_rate_30d'] = 'mean'
        
        # Add delay metrics if available
        if 'carrier_median_delay_min' in self.mmt.columns:
            agg_dict['carrier_median_delay_min'] = ['mean', 'median']
        
        # Add cost metrics if available
        if 'Delivery_Cost_INR' in self.mmt.columns:
            agg_dict['Delivery_Cost_INR'] = ['mean', 'std']
        elif 'delivery_cost' in self.mmt.columns:
            agg_dict['delivery_cost'] = ['mean', 'std']
        
        # Always count orders
        agg_dict['Order_ID'] = 'count'
        
        if len(agg_dict) <= 1:  # Only Order_ID
            return pd.DataFrame()
        
        # Group by carrier and compute statistics
        carrier_stats = self.mmt.groupby('Carrier').agg(agg_dict).reset_index()
        
        # Flatten multi-level columns
        new_cols = ['Carrier']
        for col in carrier_stats.columns[1:]:
            if isinstance(col, tuple):
                if col[1] == '':
                    new_cols.append(col[0])
                else:
                    new_cols.append(f"{col[0]}_{col[1]}")
            else:
                new_cols.append(col)
        
        carrier_stats.columns = new_cols
        
        # Rename to standardized names
        col_mapping = {
            'CRI_mean': 'CRI_Mean',
            'CRI_std': 'CRI_Std',
            'CRI_count': 'CRI_Count',
            'carrier_late_rate_30d_mean': 'Late_Rate',
            'carrier_late_rate_30d': 'Late_Rate',
            'carrier_median_delay_min_mean': 'Delay_Mean',
            'carrier_median_delay_min_median': 'Delay_Median',
            'Delivery_Cost_INR_mean': 'Cost_Mean',
            'Delivery_Cost_INR_std': 'Cost_Std',
            'delivery_cost_mean': 'Cost_Mean',
            'delivery_cost_std': 'Cost_Std',
            'Order_ID_count': 'N_Orders',
            'Order_ID': 'N_Orders'
        }
        
        carrier_stats = carrier_stats.rename(columns=col_mapping)
        
        # Set defaults for missing columns
        if 'CRI_Mean' not in carrier_stats.columns:
            carrier_stats['CRI_Mean'] = 0.5
        if 'Late_Rate' not in carrier_stats.columns:
            carrier_stats['Late_Rate'] = 0.3
        if 'Cost_Mean' not in carrier_stats.columns:
            carrier_stats['Cost_Mean'] = 500
        if 'N_Orders' not in carrier_stats.columns:
            carrier_stats['N_Orders'] = 10
        
        # Compute reliability score (0-1, higher is better)
        carrier_stats['Reliability_Score'] = (
            carrier_stats['CRI_Mean'] * 0.6 +
            (1 - carrier_stats['Late_Rate']) * 0.4
        )
        
        # Compute cost efficiency (cost per successful delivery)
        carrier_stats['Cost_Efficiency'] = carrier_stats['Cost_Mean'] / (
            1 + carrier_stats['Late_Rate']
        )
        
        return carrier_stats.sort_values('Reliability_Score', ascending=False)
    
    def _build_route_profiles(self):
        """Build route performance profiles from historical data"""
        if 'Origin' not in self.mmt.columns or 'Destination' not in self.mmt.columns:
            return pd.DataFrame()
        
        # Check which columns exist
        agg_dict = {}
        
        if 'RRI' in self.mmt.columns:
            agg_dict['RRI'] = ['mean', 'std']
        if 'distance_km' in self.mmt.columns:
            agg_dict['distance_km'] = 'mean'
        if 'traffic_delay_min' in self.mmt.columns:
            agg_dict['traffic_delay_min'] = ['mean', 'std']
        if 'fuel_cost' in self.mmt.columns:
            agg_dict['fuel_cost'] = 'mean'
        if 'toll_cost' in self.mmt.columns:
            agg_dict['toll_cost'] = 'mean'
        
        agg_dict['Order_ID'] = 'count'
        
        if len(agg_dict) <= 1:
            return pd.DataFrame()
        
        route_stats = self.mmt.groupby(['Origin', 'Destination']).agg(agg_dict).reset_index()
        
        # Flatten column names
        new_cols = ['Origin', 'Destination']
        for col in route_stats.columns[2:]:
            if isinstance(col, tuple):
                if col[1] == '':
                    new_cols.append(col[0])
                else:
                    new_cols.append(f"{col[0]}_{col[1]}")
            else:
                new_cols.append(col)
        
        route_stats.columns = new_cols
        
        # Rename to standardized names
        col_mapping = {
            'RRI_mean': 'RRI_Mean',
            'RRI_std': 'RRI_Std',
            'distance_km_mean': 'Distance',
            'distance_km': 'Distance',
            'traffic_delay_min_mean': 'Traffic_Mean',
            'traffic_delay_min_std': 'Traffic_Std',
            'fuel_cost_mean': 'Fuel_Cost',
            'fuel_cost': 'Fuel_Cost',
            'toll_cost_mean': 'Toll_Cost',
            'toll_cost': 'Toll_Cost',
            'Order_ID_count': 'N_Orders',
            'Order_ID': 'N_Orders'
        }
        
        route_stats = route_stats.rename(columns=col_mapping)
        
        # Set defaults
        if 'RRI_Mean' not in route_stats.columns:
            route_stats['RRI_Mean'] = 0.5
        if 'RRI_Std' not in route_stats.columns:
            route_stats['RRI_Std'] = 0.1
        if 'Distance' not in route_stats.columns:
            route_stats['Distance'] = 500
        if 'Traffic_Mean' not in route_stats.columns:
            route_stats['Traffic_Mean'] = 30
        if 'Traffic_Std' not in route_stats.columns:
            route_stats['Traffic_Std'] = 10
        if 'Fuel_Cost' not in route_stats.columns:
            route_stats['Fuel_Cost'] = 200
        if 'Toll_Cost' not in route_stats.columns:
            route_stats['Toll_Cost'] = 100
        if 'N_Orders' not in route_stats.columns:
            route_stats['N_Orders'] = 10
        
        # Route risk score
        route_stats['Risk_Score'] = (
            route_stats['RRI_Mean'] * 0.5 +
            (route_stats['Traffic_Mean'] / 100) * 0.3 +
            (route_stats['RRI_Std'] * 0.2)  # Uncertainty penalty
        )
        
        return route_stats.sort_values('Risk_Score', ascending=True)
    
    def _build_vehicle_profiles(self):
        """Build vehicle capability profiles from actual fleet data"""
        if 'VQI' not in self.mmt.columns:
            return pd.DataFrame()
        
        # First, calculate VQI and create quality tier bins
        vehicle_stats = self.mmt.copy()
        vehicle_stats['Quality_Tier'] = pd.cut(vehicle_stats['VQI'], 
                                             bins=4, 
                                             labels=['Low', 'Medium', 'High', 'Premium'])
        
        # Check which columns exist
        agg_dict = {'VQI': ['mean', 'std']}
        
        if 'kmpl' in vehicle_stats.columns:
            agg_dict['kmpl'] = 'mean'
        if 'co2_per_km' in vehicle_stats.columns:
            agg_dict['co2_per_km'] = 'mean'
        if 'vehicle_age_years' in vehicle_stats.columns:
            agg_dict['vehicle_age_years'] = 'mean'
        
        agg_dict['Order_ID'] = 'count'
        
        # Aggregate by quality tier
        vehicle_stats = vehicle_stats.groupby('Quality_Tier', observed=True).agg(agg_dict).reset_index()
        
        # Flatten multi-level columns
        new_cols = ['Quality_Tier']
        for col in vehicle_stats.columns[1:]:
            if isinstance(col, tuple):
                if col[1] == '':
                    new_cols.append(col[0])
                else:
                    new_cols.append(f"{col[0]}_{col[1]}")
            else:
                new_cols.append(col)
        
        vehicle_stats.columns = new_cols
        
        # Rename to standardized names
        col_mapping = {
            'VQI_mean': 'VQI_Mean',
            'VQI_std': 'VQI_Std',
            'kmpl_mean': 'KMPL_Mean',
            'kmpl': 'KMPL_Mean',
            'co2_per_km_mean': 'CO2_Mean',
            'co2_per_km': 'CO2_Mean',
            'vehicle_age_years_mean': 'Age_Mean',
            'vehicle_age_years': 'Age_Mean',
            'Order_ID_count': 'N_Orders',
            'Order_ID': 'N_Orders'
        }
        
        vehicle_stats = vehicle_stats.rename(columns=col_mapping)
        
        # Set defaults
        if 'KMPL_Mean' not in vehicle_stats.columns:
            vehicle_stats['KMPL_Mean'] = 7.0
        if 'CO2_Mean' not in vehicle_stats.columns:
            vehicle_stats['CO2_Mean'] = 0.35
        if 'Age_Mean' not in vehicle_stats.columns:
            vehicle_stats['Age_Mean'] = 3.0
        if 'N_Orders' not in vehicle_stats.columns:
            vehicle_stats['N_Orders'] = 10
        
        # Add realistic cost premium based on quality tier
        quality_premiums = {
            'Low': 0,
            'Medium': 100,
            'High': 200,
            'Premium': 400
        }
        vehicle_stats['Cost_Premium'] = vehicle_stats['Quality_Tier'].map(quality_premiums)
        
        return vehicle_stats.sort_values('VQI_Mean', ascending=False)
    
    def _train_action_selector(self):
        """
        Train ML model to predict best action type based on order characteristics
        
        This learns patterns: 
        - High CRI variance → carrier swap beneficial
        - High RRI → route optimization beneficial  
        - High VQI variance → vehicle upgrade beneficial
        """
        if len(self.mmt) < 50:
            return None  # Not enough data
        
        # Create training data from historical success patterns
        # In production, this would use A/B test results
        X_features = []
        y_actions = []
        
        for idx, row in self.mmt.sample(min(200, len(self.mmt))).iterrows():
            features = [
                row.get('CRI', 0.5),
                row.get('RRI', 0.5),
                row.get('VQI', 0.5),
                row.get('LPI', 0.5),
                row.get('carrier_late_rate_30d', 0.3),
                row.get('traffic_delay_min', 0) / 100,  # Normalize
                row.get('distance_km', 0) / 1000  # Normalize
            ]
            X_features.append(features)
            
            # Heuristic action assignment (in production: use actual intervention results)
            if row.get('CRI', 0.5) < 0.4:
                action = 0  # carrier_swap
            elif row.get('RRI', 0.5) > 0.6:
                action = 1  # route_tweak
            else:
                action = 2  # vehicle_reassignment
            
            y_actions.append(action)
        
        # Train random forest to learn action selection patterns
        model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X_features, y_actions)
        
        return model
    
    def recommend_carrier_swap(self, order_row: pd.Series, C_FP: float = 200) -> Dict:
        """
        Recommend best alternative carrier with REALISTIC improvements
        
        Returns dict with: new_carrier, delta_risk, delta_cost, expected_cost
        """
        current_carrier = order_row.get('Carrier', 'Unknown')
        current_CRI = order_row.get('CRI', 0.5)
        current_cost = order_row.get('Delivery_Cost_INR', 500)
        current_risk = order_row.get('delay_probability', 0.5)
        
        # Only recommend if carrier profiles available
        if len(self.carrier_profiles) == 0:
            return {
                'action': 'carrier_swap',
                'new_carrier': current_carrier,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        # Find better carriers (higher CRI AND lower cost efficiency)
        if 'CRI_Mean' not in self.carrier_profiles.columns or 'N_Orders' not in self.carrier_profiles.columns:
            return {
                'action': 'carrier_swap',
                'new_carrier': current_carrier,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        better_carriers = self.carrier_profiles[
            (self.carrier_profiles['CRI_Mean'] > current_CRI + 0.02) &  # Lower threshold: 2% improvement
            (self.carrier_profiles['N_Orders'] >= 5)  # Lower data requirement
        ].copy()
        
        if len(better_carriers) == 0:
            return {
                'action': 'carrier_swap',
                'new_carrier': current_carrier,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        # Select best carrier (balance reliability and cost)
        better_carriers['Score'] = (
            better_carriers.get('Reliability_Score', 0.5) * 0.7 + 
            (1 - better_carriers.get('Cost_Efficiency', 1) / better_carriers.get('Cost_Efficiency', 1).max()) * 0.3
        )
        best_carrier = better_carriers.nlargest(1, 'Score').iloc[0]
        
        # Calculate improvements (CONSERVATIVE estimates)
        delta_CRI = best_carrier.get('CRI_Mean', 0.5) - current_CRI
        delta_risk = -delta_CRI * 0.5  # Conservative: 50% CRI improvement → risk reduction
        delta_cost = best_carrier.get('Cost_Mean', 500) - current_cost
        
        return {
            'action': 'carrier_swap',
            'new_carrier': best_carrier.get('Carrier', 'Unknown'),
            'current_carrier': current_carrier,
            'delta_CRI': delta_CRI,
            'delta_risk': delta_risk,
            'delta_cost': delta_cost,
            'new_CRI': best_carrier.get('CRI_Mean', 0.5),
            'reliability_score': best_carrier.get('Reliability_Score', 0.5),
            'feasible': True
        }
    
    def recommend_route_tweak(self, order_row: pd.Series, C_FP: float = 200) -> Dict:
        """
        Recommend alternative route with REALISTIC lower risk
        
        Returns dict with: delta_RRI, delta_distance, delta_time, delta_cost, delta_CO2
        """
        origin = order_row.get('Origin', 'Unknown')
        destination = order_row.get('Destination', 'Unknown')
        current_RRI = order_row.get('RRI', 0.5)
        current_distance = order_row.get('distance_km', 500)
        current_fuel = order_row.get('fuel_cost', 200)
        current_toll = order_row.get('toll_cost', 100)
        current_risk = order_row.get('delay_probability', 0.5)
        
        # Find alternative routes to same destination with lower risk
        if len(self.route_profiles) == 0 or 'RRI_Mean' not in self.route_profiles.columns:
            return {
                'action': 'route_tweak',
                'delta_RRI': 0,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        alt_routes = self.route_profiles[
            (self.route_profiles['Destination'] == destination) &
            (self.route_profiles['Origin'] != origin) &
            (self.route_profiles['RRI_Mean'] < current_RRI - 0.02) &  # Lower threshold: 2% improvement
            (self.route_profiles['N_Orders'] >= 3)  # Lower data requirement
        ]
        
        if len(alt_routes) == 0:
            # No good alternatives found
            return {
                'action': 'route_tweak',
                'delta_RRI': 0,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        # Pick route with best risk-cost tradeoff
        alt_routes = alt_routes.copy()
        alt_routes['Score'] = (
            (current_RRI - alt_routes.get('RRI_Mean', 0.5)) * 100 -  # Risk reduction benefit
            (alt_routes.get('Fuel_Cost', 200) + alt_routes.get('Toll_Cost', 100) - current_fuel - current_toll) * 0.1  # Cost penalty
        )
        best_route = alt_routes.nlargest(1, 'Score').iloc[0]
        
        delta_RRI = best_route.get('RRI_Mean', 0.5) - current_RRI
        delta_distance = best_route.get('Distance', 500) - current_distance
        delta_fuel = best_route.get('Fuel_Cost', 200) - current_fuel
        delta_toll = best_route.get('Toll_Cost', 100) - current_toll
        delta_cost = delta_fuel + delta_toll
        delta_risk = delta_RRI * 0.4  # Conservative: 40% RRI improvement → risk reduction
        
        # Estimate time savings (10 min per 0.1 RRI improvement)
        delta_time_min = -delta_RRI * 100
        
        # CO2 estimate
        kmpl = order_row.get('kmpl', 7)
        delta_fuel_litres = delta_distance / kmpl if kmpl > 0 else 0
        delta_CO2 = delta_fuel_litres * 2.31
        
        return {
            'action': 'route_tweak',
            'delta_RRI': delta_RRI,
            'delta_risk': delta_risk,
            'delta_distance_km': delta_distance,
            'delta_time_min': delta_time_min,
            'delta_cost': delta_cost,
            'delta_CO2_kg': delta_CO2,
            'new_RRI': best_route.get('RRI_Mean', 0.5),
            'feasible': True
        }
    
    def recommend_vehicle_reassignment(self, order_row: pd.Series, C_FP: float = 200) -> Dict:
        """
        Recommend better vehicle assignment with REALISTIC improvements
        
        Returns dict with: new_vehicle_type, delta_VQI, delta_fuel, delta_CO2
        """
        current_VQI = order_row.get('VQI', 0.5)
        current_kmpl = order_row.get('kmpl', 7)
        current_co2 = order_row.get('co2_per_km', 0.35)
        distance = order_row.get('distance_km', 500)
        current_risk = order_row.get('delay_probability', 0.5)
        
        # Find better vehicles (higher VQI with reasonable cost)
        if len(self.vehicle_profiles) == 0 or 'VQI_Mean' not in self.vehicle_profiles.columns:
            return {
                'action': 'vehicle_reassignment',
                'new_vehicle_type': 'Current',
                'delta_VQI': 0,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        better_vehicles = self.vehicle_profiles[
            (self.vehicle_profiles['VQI_Mean'] > current_VQI + 0.02) &  # Lower threshold: 2% improvement
            (self.vehicle_profiles['N_Orders'] >= 5)  # Lower data requirement
        ]
        
        if len(better_vehicles) == 0:
            return {
                'action': 'vehicle_reassignment',
                'new_vehicle_type': 'Current',
                'delta_VQI': 0,
                'delta_risk': 0,
                'delta_cost': 0,
                'feasible': False
            }
        
        # Select best vehicle (balance quality and cost)
        better_vehicles = better_vehicles.copy()
        better_vehicles['Score'] = (
            (better_vehicles.get('VQI_Mean', 0.5) - current_VQI) * 100 -  # Quality benefit
            better_vehicles.get('Cost_Premium', 100) * 0.05  # Cost penalty
        )
        best_vehicle = better_vehicles.nlargest(1, 'Score').iloc[0]
        
        delta_VQI = best_vehicle.get('VQI_Mean', 0.5) - current_VQI
        delta_risk = -delta_VQI * 0.25  # Conservative: 25% VQI improvement → risk reduction
        
        # Fuel savings
        new_kmpl = best_vehicle.get('KMPL_Mean', 7.0)
        fuel_litres_old = distance / current_kmpl if current_kmpl > 0 else 0
        fuel_litres_new = distance / new_kmpl if new_kmpl > 0 else 0
        delta_fuel_litres = fuel_litres_new - fuel_litres_old
        delta_fuel_cost = delta_fuel_litres * 100  # ₹100 per liter
        
        # CO2 savings
        delta_CO2_kg = (best_vehicle.get('CO2_Mean', 0.35) - current_co2) * distance
        
        # Total cost includes premium + fuel difference
        delta_cost = best_vehicle.get('Cost_Premium', 100) + delta_fuel_cost
        
        return {
            'action': 'vehicle_reassignment',
            'new_vehicle_type': str(best_vehicle.get('Quality_Tier', 'Unknown')),
            'delta_VQI': delta_VQI,
            'delta_risk': delta_risk,
            'delta_fuel_cost': delta_fuel_cost,
            'delta_CO2_kg': delta_CO2_kg,
            'cost_premium': best_vehicle.get('Cost_Premium', 100),
            'delta_cost': delta_cost,
            'new_VQI': best_vehicle.get('VQI_Mean', 0.5),
            'feasible': True
        }
    
    def prescribe_best_action(self, order_row: pd.Series, C_FN: float = 1000, 
                             C_FP: float = 200) -> Dict:
        """
        Evaluate all 3 actions and select the one with MAXIMUM NET BENEFIT
        
        Returns: best_action dict with all details INCLUDING proper cost breakdown:
            - action_cost: Cost to take the action (positive)
            - penalty_avoided: Penalty we avoid by acting (positive)
            - net_benefit: penalty_avoided - action_cost (POSITIVE if worthwhile)
            - expected_total_cost: Total cost if we take action (residual risk + action cost)
        """
        # Get all three options
        carrier_rec = self.recommend_carrier_swap(order_row, C_FP)
        route_rec = self.recommend_route_tweak(order_row, C_FP)
        vehicle_rec = self.recommend_vehicle_reassignment(order_row, C_FP)
        
        # Get current baseline
        current_risk = order_row.get('delay_probability', 0.5)
        baseline_cost = current_risk * C_FN  # Cost if we do nothing
        
        # Evaluate each option's TRUE net benefit
        for action_rec in [carrier_rec, route_rec, vehicle_rec]:
            if action_rec.get('feasible', False):
                # Risk reduction from this action
                risk_reduction = abs(action_rec.get('delta_risk', 0))
                residual_risk = max(0.01, current_risk - risk_reduction)  # Min 1% residual
                
                # Real costs
                intervention_cost = C_FP  # Base intervention cost
                incremental_cost = action_rec.get('delta_cost', 0)  # Extra cost (can be negative = savings)
                total_action_cost = intervention_cost + incremental_cost
                
                # Benefits
                penalty_after_action = residual_risk * C_FN
                penalty_avoided = baseline_cost - penalty_after_action
                
                # NET BENEFIT = what we save - what we spend
                net_benefit = penalty_avoided - total_action_cost
                
                # Update action record with CORRECTED metrics
                action_rec['action_cost'] = total_action_cost
                action_rec['penalty_avoided'] = penalty_avoided
                action_rec['net_benefit'] = net_benefit
                action_rec['residual_risk'] = residual_risk
                action_rec['roi'] = (net_benefit / total_action_cost * 100) if total_action_cost > 0 else 0
                action_rec['expected_cost'] = penalty_after_action + total_action_cost
        
        # Select action with MAXIMUM NET BENEFIT (not minimum cost)
        feasible_options = [opt for opt in [carrier_rec, route_rec, vehicle_rec] if opt.get('feasible', False)]
        
        if len(feasible_options) == 0:
            # No feasible actions - recommend monitoring only
            return {
                'action': 'monitor_only',
                'reason': 'No cost-effective improvements available',
                'expected_cost': baseline_cost,
                'action_cost': 0,
                'penalty_avoided': 0,
                'net_benefit': 0,
                'roi': 0,
                'residual_risk': current_risk,
                'feasible': True
            }
        
        # FILTER: Only recommend if net benefit > 0 (positive ROI)
        positive_roi_options = [opt for opt in feasible_options if opt.get('net_benefit', 0) > 0]
        
        if len(positive_roi_options) == 0:
            # No action is cost-effective
            return {
                'action': 'monitor_only',
                'reason': 'No action has positive ROI',
                'expected_cost': baseline_cost,
                'action_cost': 0,
                'penalty_avoided': 0,
                'net_benefit': 0,
                'roi': 0,
                'residual_risk': current_risk,
                'feasible': True
            }
        
        # Select action with BEST net benefit
        best_action = max(positive_roi_options, key=lambda x: x.get('net_benefit', 0))
        
        return best_action
    
    def generate_prescriptions_for_dataset(self, orders_df: pd.DataFrame, 
                                          delay_probabilities: np.ndarray,
                                          threshold: float = 0.5,
                                          C_FN: float = 1000,
                                          C_FP: float = 200) -> pd.DataFrame:
        """
        Generate prescriptions for all at-risk orders
        
        orders_df: DataFrame with order features
        delay_probabilities: array of predicted delay probabilities
        threshold: risk threshold above which to prescribe action
        """
        print(f"\n💊 Generating prescriptions for at-risk orders (risk ≥ {threshold:.2f})...")
        
        # Add probabilities to dataframe
        orders_with_risk = orders_df.copy()
        orders_with_risk['delay_probability'] = delay_probabilities
        
        # Filter at-risk orders
        at_risk = orders_with_risk[orders_with_risk['delay_probability'] >= threshold].copy()
        
        print(f"  Found {len(at_risk)} at-risk orders (out of {len(orders_df)})")
        
        if len(at_risk) == 0:
            return pd.DataFrame()
        
        # Generate prescriptions
        prescriptions = []
        for idx, row in at_risk.iterrows():
            best_action = self.prescribe_best_action(row, C_FN, C_FP)
            
            prescription = {
                'Order_ID': row.get('Order_ID', f'Order_{idx}'),
                'Delay_Probability': row['delay_probability'],
                'Action': best_action.get('action', 'no_action'),
                'Action_Cost_INR': best_action.get('action_cost', 0),  # Fixed: actual cost
                'Penalty_Avoided_INR': best_action.get('penalty_avoided', 0),  # Fixed: benefit
                'Net_Benefit_INR': best_action.get('net_benefit', 0),  # Fixed: net value
                'Expected_Total_Cost_INR': best_action.get('expected_cost', 0),  # Total if we act
                'Details': str(best_action)
            }
            
            # Add action-specific details
            if best_action['action'] == 'carrier_swap':
                prescription['Current_Carrier'] = best_action.get('current_carrier', 'Unknown')
                prescription['New_Carrier'] = best_action.get('new_carrier', 'Unknown')
                prescription['Delta_Risk'] = best_action.get('delta_risk', 0)
                prescription['Delta_Cost'] = best_action.get('delta_cost', 0)
            elif best_action['action'] == 'route_tweak':
                prescription['Delta_Distance_KM'] = best_action.get('delta_distance_km', 0)
                prescription['Delta_Time_Min'] = best_action.get('delta_time_min', 0)
                prescription['Delta_CO2_KG'] = best_action.get('delta_CO2_kg', 0)
            elif best_action['action'] == 'vehicle_reassignment':
                prescription['New_Vehicle_Type'] = best_action.get('new_vehicle_type', 'Unknown')
                prescription['Delta_Fuel_Cost'] = best_action.get('delta_fuel_cost', 0)
                prescription['Delta_CO2_KG'] = best_action.get('delta_CO2_kg', 0)
            
            prescriptions.append(prescription)
        
        prescriptions_df = pd.DataFrame(prescriptions)
        
        print(f"  ✓ Generated {len(prescriptions_df)} prescriptions")
        print(f"  Actions breakdown:")
        print(prescriptions_df['Action'].value_counts().to_string())
        
        return prescriptions_df


def simulate_policy_impact(prescriptions_df: pd.DataFrame, 
                          C_FN: float = 1000,
                          C_FP: float = 200) -> Dict:
    """
    Simulate the business impact of following all prescriptions
    
    Returns dict with: avoided_delays, action_costs, penalties_avoided, net_savings, CO2_impact
    """
    print("\n📊 Simulating policy impact...")
    
    if len(prescriptions_df) == 0:
        return {
            'total_at_risk_orders': 0,
            'actions_taken': 0,
            'estimated_avoided_delays': 0,
            'action_costs': 0,
            'penalties_avoided': 0,
            'net_savings': 0,
            'CO2_reduction_kg': 0
        }
    
    total_at_risk = len(prescriptions_df)
    
    # Use the new columns if available
    if 'Net_Benefit_INR' in prescriptions_df.columns:
        action_costs = prescriptions_df['Action_Cost_INR'].sum()
        penalties_avoided = prescriptions_df['Penalty_Avoided_INR'].sum()
        net_savings = prescriptions_df['Net_Benefit_INR'].sum()
    else:
        # Fallback to old calculation
        prescriptions_df['risk_reduction'] = 0.0
        
        if 'Delta_Risk' in prescriptions_df.columns:
            prescriptions_df['risk_reduction'] = -prescriptions_df['Delta_Risk'].fillna(0)
        
        # Conservative: assume 70% effectiveness
        effectiveness = 0.7
        estimated_avoided_delays = (prescriptions_df['risk_reduction'] * effectiveness).sum()
        
        # Costs
        action_costs = prescriptions_df.get('Expected_Cost_INR', prescriptions_df.get('Action_Cost_INR', pd.Series([0]))).sum()
        
        # Penalties avoided
        penalties_avoided = estimated_avoided_delays * C_FN
        
        # Net savings
        net_savings = penalties_avoided - action_costs
    
    # CO2 impact
    co2_columns = ['Delta_CO2_KG']
    co2_reduction = 0
    for col in co2_columns:
        if col in prescriptions_df.columns:
            co2_reduction += prescriptions_df[col].fillna(0).sum()
    
    # Estimate avoided delays from risk reduction
    if 'risk_reduction' in locals():
        estimated_avoided_delays = (prescriptions_df['risk_reduction'] * 0.7).sum()
    else:
        estimated_avoided_delays = penalties_avoided / C_FN if C_FN > 0 else 0
    
    impact = {
        'total_at_risk_orders': total_at_risk,
        'actions_taken': len(prescriptions_df[prescriptions_df['Action'] != 'no_action']),
        'estimated_avoided_delays': estimated_avoided_delays,
        'action_costs': action_costs,
        'penalties_avoided': penalties_avoided,
        'net_savings': net_savings,
        'CO2_reduction_kg': abs(co2_reduction)
    }
    
    print(f"  At-risk orders:         {impact['total_at_risk_orders']}")
    print(f"  Actions taken:          {impact['actions_taken']}")
    print(f"  Estimated avoided delays: {impact['estimated_avoided_delays']:.1f}")
    print(f"  Action costs:           ₹{impact['action_costs']:,.0f}")
    print(f"  Penalties avoided:      ₹{impact['penalties_avoided']:,.0f}")
    print(f"  Net savings:            ₹{impact['net_savings']:,.0f}")
    print(f"  CO2 reduction:          {impact['CO2_reduction_kg']:.1f} kg")
    
    return impact


# ═══════════════════════════════════════════════════════════════
# OR-TOOLS OPTIMIZATION ENGINE
# ═══════════════════════════════════════════════════════════════

class OptimizedPrescriptionEngine:
    """
    Solver-backed prescription optimization using OR-Tools
    
    Formulation:
        Minimize: Σ (action_cost[i] + residual_risk[i] * C_FN)
        Subject to:
            - Total budget constraint: Σ action_cost[i] ≤ Budget
            - Carrier capacity: Σ swap_to_carrier[c] ≤ Capacity[c]
            - SLA compliance: action must reduce risk
            - Emission caps: Σ delta_CO2[i] ≤ Emission_Cap
    
    This elevates heuristic recommendations → optimized action plan
    """
    
    def __init__(self, prescriptions_df: pd.DataFrame, C_FN: float = 5000, C_FP: float = 500):
        """
        Args:
            prescriptions_df: DataFrame with prescription recommendations
            C_FN: Cost of false negative (₹ per missed delay)
            C_FP: Cost of false positive baseline
        """
        if not ORTOOLS_AVAILABLE:
            raise ImportError("OR-Tools not installed. Install with: pip install ortools")
        
        self.prescriptions = prescriptions_df
        self.C_FN = C_FN
        self.C_FP = C_FP
        self.solver = None
        self.solution = None
    
    def optimize_action_plan(
        self,
        budget_limit: float = None,
        carrier_capacity: Dict[str, int] = None,
        emission_cap: float = None,
        min_risk_reduction: float = 0.1,
        top_n: int = None
    ) -> pd.DataFrame:
        """
        Solve constrained optimization to find best action mix
        
        Args:
            budget_limit: Maximum total action cost (₹)
            carrier_capacity: Dict of carrier -> max additional orders
            emission_cap: Maximum allowed CO2 increase (kg)
            min_risk_reduction: Minimum risk reduction required per action
            top_n: Only optimize over top-N riskiest orders
        
        Returns:
            DataFrame with selected actions and optimization metrics
        """
        print("\n🔧 OR-Tools Optimization Engine")
        print("="*70)
        
        # Filter to top-N if specified
        df = self.prescriptions.copy()
        if top_n and len(df) > top_n:
            df = df.nlargest(top_n, 'Delay_Probability')
            print(f"  Optimizing over top {top_n} riskiest orders")
        
        n_orders = len(df)
        
        if n_orders == 0:
            print("  No orders to optimize")
            return pd.DataFrame()
        
        # Create solver
        solver = pywraplp.Solver.CreateSolver('SCIP')
        if not solver:
            print("  ❌ SCIP solver not available")
            return df
        
        # Decision variables: x[i] = 1 if we take action on order i
        x = {}
        for i in range(n_orders):
            x[i] = solver.IntVar(0, 1, f'action_{i}')
        
        print(f"  Variables: {n_orders} binary decisions")
        
        # Objective: Minimize total expected cost
        objective = solver.Objective()
        
        for i in range(n_orders):
            action_cost = df.iloc[i].get('Expected_Cost_INR', self.C_FP)
            delay_prob = df.iloc[i].get('Delay_Probability', 0.5)
            risk_reduction = abs(df.iloc[i].get('Delta_Risk', 0.2))
            
            # Cost if action taken: action_cost + residual_risk * C_FN
            cost_if_action = action_cost + max(0, delay_prob - risk_reduction) * self.C_FN
            
            # Cost if no action: full risk * C_FN
            cost_if_no_action = delay_prob * self.C_FN
            
            # Coefficient: taking action saves (cost_no_action - cost_action)
            # Minimize -savings = maximize savings
            savings = cost_if_no_action - cost_if_action
            objective.SetCoefficient(x[i], -savings)  # Negative because we minimize
        
        objective.SetMinimization()
        
        # Constraints
        constraint_count = 0
        
        # 1. Budget constraint
        if budget_limit:
            budget_constraint = solver.Constraint(0, budget_limit)
            for i in range(n_orders):
                action_cost = df.iloc[i].get('Expected_Cost_INR', self.C_FP)
                budget_constraint.SetCoefficient(x[i], action_cost)
            constraint_count += 1
            print(f"  Constraint: Budget ≤ ₹{budget_limit:,.0f}")
        
        # 2. Carrier capacity constraints
        if carrier_capacity:
            # Group actions by target carrier
            for carrier, capacity in carrier_capacity.items():
                carrier_orders = []
                for i in range(n_orders):
                    if df.iloc[i].get('New_Carrier') == carrier:
                        carrier_orders.append(i)
                
                if carrier_orders:
                    carrier_constraint = solver.Constraint(0, capacity)
                    for i in carrier_orders:
                        carrier_constraint.SetCoefficient(x[i], 1)
                    constraint_count += 1
            
            print(f"  Constraint: Carrier capacities for {len(carrier_capacity)} carriers")
        
        # 3. Emission cap
        if emission_cap is not None:
            emission_constraint = solver.Constraint(-solver.infinity(), emission_cap)
            for i in range(n_orders):
                delta_co2 = df.iloc[i].get('Delta_CO2_KG', 0)
                emission_constraint.SetCoefficient(x[i], delta_co2)
            constraint_count += 1
            print(f"  Constraint: CO₂ ≤ {emission_cap:.0f} kg")
        
        # 4. Minimum risk reduction (quality constraint)
        if min_risk_reduction > 0:
            for i in range(n_orders):
                risk_reduction = abs(df.iloc[i].get('Delta_Risk', 0))
                if risk_reduction < min_risk_reduction:
                    # Force x[i] = 0 (don't take this action)
                    solver.Add(x[i] == 0)
            print(f"  Constraint: Min risk reduction ≥ {min_risk_reduction:.2f}")
        
        print(f"  Total constraints: {constraint_count}")
        
        # Solve
        print("\n  🚀 Solving MIP...")
        status = solver.Solve()
        
        if status == pywraplp.Solver.OPTIMAL:
            print("  ✅ Optimal solution found!")
        elif status == pywraplp.Solver.FEASIBLE:
            print("  ✅ Feasible solution found (not proven optimal)")
        else:
            print(f"  ❌ No solution found (status: {status})")
            return df
        
        # Extract solution
        selected_actions = []
        total_action_cost = 0
        total_savings = 0
        total_co2_change = 0
        
        for i in range(n_orders):
            if x[i].solution_value() > 0.5:  # Binary: 1 = selected
                order = df.iloc[i].to_dict()
                order['Selected'] = True
                selected_actions.append(order)
                
                total_action_cost += order.get('Expected_Cost_INR', 0)
                
                # Compute savings
                delay_prob = order.get('Delay_Probability', 0.5)
                risk_reduction = abs(order.get('Delta_Risk', 0.2))
                cost_no_action = delay_prob * self.C_FN
                cost_action = order.get('Expected_Cost_INR', self.C_FP) + max(0, delay_prob - risk_reduction) * self.C_FN
                total_savings += (cost_no_action - cost_action)
                
                total_co2_change += order.get('Delta_CO2_KG', 0)
        
        solution_df = pd.DataFrame(selected_actions)
        
        # Summary
        print("\n" + "="*70)
        print("  📊 OPTIMIZATION RESULTS")
        print("="*70)
        print(f"  Orders considered:      {n_orders}")
        print(f"  Actions selected:       {len(solution_df)}")
        print(f"  Total action cost:      ₹{total_action_cost:,.0f}")
        print(f"  Total expected savings: ₹{total_savings:,.0f}")
        print(f"  Net benefit:            ₹{total_savings - total_action_cost:,.0f}")
        print(f"  CO₂ impact:             {total_co2_change:+.1f} kg")
        print(f"  Solve time:             {solver.WallTime():.2f} ms")
        print("="*70 + "\n")
        
        self.solver = solver
        self.solution = solution_df
        
        return solution_df
    
    def get_pareto_frontier(
        self,
        budget_range: List[float],
        emission_cap: float = None
    ) -> pd.DataFrame:
        """
        Generate Pareto frontier: Cost vs Savings trade-off
        
        Solves optimization at multiple budget points to trace frontier
        
        Args:
            budget_range: List of budget limits to evaluate
            emission_cap: Optional CO2 constraint
        
        Returns:
            DataFrame with (Budget, Actions, Cost, Savings, Net_Benefit, CO2)
        """
        print("\n📈 Computing Pareto Frontier...")
        
        frontier_points = []
        
        for budget in budget_range:
            try:
                solution = self.optimize_action_plan(
                    budget_limit=budget,
                    emission_cap=emission_cap,
                    top_n=100  # Limit for speed
                )
                
                if len(solution) > 0:
                    total_cost = solution['Expected_Cost_INR'].sum()
                    
                    # Compute savings
                    total_savings = 0
                    for idx, row in solution.iterrows():
                        delay_prob = row.get('Delay_Probability', 0.5)
                        risk_reduction = abs(row.get('Delta_Risk', 0.2))
                        cost_no_action = delay_prob * self.C_FN
                        cost_action = row.get('Expected_Cost_INR', self.C_FP) + max(0, delay_prob - risk_reduction) * self.C_FN
                        total_savings += (cost_no_action - cost_action)
                    
                    co2_impact = solution['Delta_CO2_KG'].sum() if 'Delta_CO2_KG' in solution.columns else 0
                    
                    frontier_points.append({
                        'Budget_Limit': budget,
                        'Actions_Taken': len(solution),
                        'Total_Cost': total_cost,
                        'Total_Savings': total_savings,
                        'Net_Benefit': total_savings - total_cost,
                        'CO2_Impact_KG': co2_impact
                    })
            except Exception as e:
                print(f"  Warning: Failed at budget ₹{budget:,.0f}: {e}")
        
        frontier_df = pd.DataFrame(frontier_points)
        
        print(f"  ✓ Computed {len(frontier_df)} Pareto points")
        
        return frontier_df

