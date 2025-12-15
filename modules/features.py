"""
Features Module - Master Modelling Table (MMT) & Feature Engineering
Creates unified dataset with advanced composite metrics
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Build Master Modelling Table and engineer features"""
    
    def __init__(self, datasets: dict):
        self.datasets = datasets
        self.mmt = None
        self.scaler = MinMaxScaler()
        self.priority_weights = {'Express': 1.3, 'Standard': 1.0, 'Economy': 0.8}
        
    def build_master_table(self):
        """Join all datasets into single Master Modelling Table"""
        print("🔧 Building Master Modelling Table (MMT)...")
        
        # Start with orders as base
        mmt = self.datasets['orders'].copy()
        print(f"  Starting with orders: {len(mmt)} rows")
        
        # Join delivery performance
        if self.datasets['delivery_performance'] is not None:
            mmt = mmt.merge(
                self.datasets['delivery_performance'],
                on='Order_ID',
                how='left',
                suffixes=('', '_delivery')
            )
            print(f"  After delivery join: {len(mmt)} rows")
        
        # Join routes distance
        if self.datasets['routes_distance'] is not None:
            mmt = mmt.merge(
                self.datasets['routes_distance'],
                on='Order_ID',
                how='left',
                suffixes=('', '_route')
            )
            print(f"  After routes join: {len(mmt)} rows")
        
        # Join cost breakdown
        if self.datasets['cost_breakdown'] is not None:
            mmt = mmt.merge(
                self.datasets['cost_breakdown'],
                on='Order_ID',
                how='left',
                suffixes=('', '_cost')
            )
            print(f"  After cost join: {len(mmt)} rows")
        
        # Join customer feedback (optional, may have missing)
        if self.datasets['customer_feedback'] is not None:
            feedback_agg = self.datasets['customer_feedback'].groupby('Order_ID').agg({
                'Rating': 'mean',
                'Would_Recommend': lambda x: (x == 'Yes').mean()
            }).reset_index()
            feedback_agg.columns = ['Order_ID', 'Customer_Rating_Feedback', 'Recommend_Rate']
            
            mmt = mmt.merge(feedback_agg, on='Order_ID', how='left')
            print(f"  After feedback join: {len(mmt)} rows")
        
        self.mmt = mmt
        print(f"✓ MMT built: {len(mmt)} rows × {len(mmt.columns)} columns")
        return mmt
    
    def create_target_variable(self):
        """Create binary delay target: y=1 if delayed"""
        print("🎯 Creating target variable...")
        
        if self.mmt is None:
            raise ValueError("Must build MMT first!")
        
        # Delayed if actual > promised OR status indicates delay
        delay_statuses = ['Late', 'Delayed', 'Failed', 'Severely-Delayed', 'Slightly-Delayed']
        
        self.mmt['is_delayed'] = 0
        
        # Condition 1: Actual time > Promised time
        if 'Actual_Delivery_Days' in self.mmt.columns and 'Promised_Delivery_Days' in self.mmt.columns:
            condition1 = self.mmt['Actual_Delivery_Days'] > self.mmt['Promised_Delivery_Days']
            self.mmt.loc[condition1, 'is_delayed'] = 1
        
        # Condition 2: Status indicates delay
        if 'Delivery_Status' in self.mmt.columns:
            condition2 = self.mmt['Delivery_Status'].isin(delay_statuses)
            self.mmt.loc[condition2, 'is_delayed'] = 1
        
        delay_rate = self.mmt['is_delayed'].mean() * 100
        print(f"  Target created: {delay_rate:.1f}% delayed orders")
        print(f"  Delayed: {self.mmt['is_delayed'].sum()}, On-time: {(1-self.mmt['is_delayed']).sum()}")
        
        return self.mmt['is_delayed']
    
    def engineer_basic_features(self):
        """Create basic derived features"""
        print("⚙️ Engineering basic features...")
        
        # Distance & delay features
        if 'Distance_KM' in self.mmt.columns:
            self.mmt['distance_km'] = self.mmt['Distance_KM'].fillna(self.mmt['Distance_KM'].median())
        else:
            self.mmt['distance_km'] = 0
        
        if 'Traffic_Delay_Minutes' in self.mmt.columns:
            self.mmt['traffic_delay_min'] = self.mmt['Traffic_Delay_Minutes'].fillna(0)
        else:
            self.mmt['traffic_delay_min'] = 0
        
        # Delay per 100km (normalized delay intensity)
        self.mmt['delay_per_100km'] = (
            100 * self.mmt['traffic_delay_min'] / self.mmt['distance_km'].replace(0, 1)
        )
        
        # Weather impact (convert to numeric score)
        if 'Weather_Impact' in self.mmt.columns:
            weather_map = {'None': 0.0, 'Low': 0.3, 'Medium': 0.6, 'High': 1.0}
            self.mmt['weather_impact_score'] = (
                self.mmt['Weather_Impact']
                .fillna('None')
                .map(weather_map)
                .fillna(0.0)
            )
        else:
            self.mmt['weather_impact_score'] = 0.0
        
        # Priority weight
        self.mmt['priority_weight'] = (
            self.mmt['Priority']
            .fillna('Standard')
            .map(self.priority_weights)
            .fillna(1.0)
        )
        
        # Order value
        if 'Order_Value_INR' in self.mmt.columns:
            self.mmt['order_value'] = self.mmt['Order_Value_INR'].fillna(
                self.mmt['Order_Value_INR'].median()
            )
        else:
            self.mmt['order_value'] = 0
        
        # Special handling flag
        if 'Special_Handling' in self.mmt.columns:
            self.mmt['special_handling_flag'] = (
                self.mmt['Special_Handling']
                .fillna('None')
                .apply(lambda x: 0 if x == 'None' else 1)
            )
        else:
            self.mmt['special_handling_flag'] = 0
        
        print(f"  ✓ Basic features created")
    
    def add_carrier_features(self):
        """Add carrier reliability metrics"""
        print("📦 Computing carrier reliability features...")
        
        if 'Carrier' not in self.mmt.columns or 'is_delayed' not in self.mmt.columns:
            print("  ⚠ Carrier or target missing, skipping carrier features")
            return
        
        # Carrier aggregation statistics
        carrier_stats = self.mmt.groupby('Carrier').agg({
            'is_delayed': ['mean', 'count'],
            'traffic_delay_min': 'median',
            'Delivery_Cost_INR': 'mean'
        }).reset_index()
        
        carrier_stats.columns = ['Carrier', 'carrier_late_rate_30d', 'carrier_n_deliveries',
                                'carrier_median_delay_min', 'carrier_avg_cost']
        
        # Merge back to MMT
        self.mmt = self.mmt.merge(carrier_stats, on='Carrier', how='left')
        
        # Fill missing carrier stats with global values
        self.mmt['carrier_late_rate_30d'].fillna(self.mmt['is_delayed'].mean(), inplace=True)
        self.mmt['carrier_n_deliveries'].fillna(10, inplace=True)
        self.mmt['carrier_median_delay_min'].fillna(self.mmt['traffic_delay_min'].median(), inplace=True)
        self.mmt['carrier_avg_cost'].fillna(500, inplace=True)
        
        print(f"  ✓ Carrier features added")
    
    def add_temporal_rolling_features(self):
        """
        Add rolling/temporal features for time-aware patterns
        
        Key innovation: Capture carrier performance trends over different windows
        - 7d window: Recent performance (reactive)
        - 14d window: Medium-term trends
        - 30d window: Long-term baseline (already exists as carrier_late_rate_30d)
        """
        print("⏰ Computing temporal rolling features...")
        
        if 'Carrier' not in self.mmt.columns or 'Order_Date' not in self.mmt.columns:
            print("  ⚠ Carrier or Order_Date missing, skipping temporal features")
            return
        
        # Ensure Order_Date is datetime
        if not pd.api.types.is_datetime64_any_dtype(self.mmt['Order_Date']):
            self.mmt['Order_Date'] = pd.to_datetime(self.mmt['Order_Date'], errors='coerce')
        
        # Sort by date for rolling calculations
        self.mmt = self.mmt.sort_values('Order_Date').reset_index(drop=True)
        
        # Extract time features
        self.mmt['day_of_week'] = self.mmt['Order_Date'].dt.dayofweek  # 0=Mon, 6=Sun
        self.mmt['week_of_year'] = self.mmt['Order_Date'].dt.isocalendar().week
        self.mmt['is_weekend'] = (self.mmt['day_of_week'] >= 5).astype(int)
        
        # Festive season flags (India: Diwali, Christmas, New Year typically Nov-Jan)
        self.mmt['is_festive_season'] = (
            (self.mmt['Order_Date'].dt.month.isin([11, 12, 1])) |
            (self.mmt['Order_Date'].dt.month == 10)  # Dussehra/Diwali
        ).astype(int)
        
        # Rolling carrier performance (7d and 14d windows)
        # Note: These use historical data only (shift=1 to prevent leakage)
        if 'is_delayed' in self.mmt.columns:
            self.mmt['carrier_late_rate_7d'] = (
                self.mmt.groupby('Carrier')['is_delayed']
                .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
            )
            self.mmt['carrier_late_rate_14d'] = (
                self.mmt.groupby('Carrier')['is_delayed']
                .transform(lambda x: x.shift(1).rolling(window=14, min_periods=1).mean())
            )
            
            # Fill NaNs with global mean
            global_late_rate = self.mmt['is_delayed'].mean()
            self.mmt['carrier_late_rate_7d'].fillna(global_late_rate, inplace=True)
            self.mmt['carrier_late_rate_14d'].fillna(global_late_rate, inplace=True)
        
        # Traffic trend (7-day rolling average of traffic delay)
        if 'traffic_delay_min' in self.mmt.columns:
            self.mmt['traffic_trend_7d'] = (
                self.mmt.groupby('Carrier')['traffic_delay_min']
                .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
            )
            self.mmt['traffic_trend_7d'].fillna(
                self.mmt['traffic_delay_min'].median(), inplace=True
            )
        
        # Order velocity (orders per day - demand pressure indicator)
        self.mmt['orders_per_day'] = (
            self.mmt.groupby('Order_Date')['Order_ID']
            .transform('count')
        )
        
        print(f"  ✓ Temporal features added:")
        if 'carrier_late_rate_7d' in self.mmt.columns:
            print(f"    carrier_late_rate_7d: {self.mmt['carrier_late_rate_7d'].mean():.3f}")
            print(f"    carrier_late_rate_14d: {self.mmt['carrier_late_rate_14d'].mean():.3f}")
        print(f"    is_weekend: {self.mmt['is_weekend'].mean()*100:.1f}% of orders")
        print(f"    is_festive_season: {self.mmt['is_festive_season'].mean()*100:.1f}% of orders")

    
    def add_vehicle_features(self):
        """Add vehicle capability metrics (global medians)"""
        print("🚛 Adding vehicle capability features...")
        
        if self.datasets['vehicle_fleet'] is None:
            print("  ⚠ Vehicle fleet data missing, using defaults")
            self.mmt['kmpl'] = 7.0
            self.mmt['vehicle_age_years'] = 3.0
            self.mmt['co2_per_km'] = 0.35
            return
        
        # Use global vehicle fleet medians (since no vehicle assignment in orders)
        fleet = self.datasets['vehicle_fleet']
        
        self.mmt['kmpl'] = fleet['Fuel_Efficiency_KM_per_L'].median()
        self.mmt['vehicle_age_years'] = fleet['Age_Years'].median()
        self.mmt['co2_per_km'] = fleet['CO2_Emissions_Kg_per_KM'].median()
        
        print(f"  ✓ Vehicle features added (global medians)")
    
    def add_cost_features(self):
        """Add cost context features"""
        print("💰 Computing cost features...")
        
        # Expected fuel cost
        if 'Fuel_Cost' in self.mmt.columns:
            self.mmt['fuel_cost'] = self.mmt['Fuel_Cost'].fillna(self.mmt['Fuel_Cost'].median())
        else:
            self.mmt['fuel_cost'] = 0
        
        if 'Toll_Charges_INR' in self.mmt.columns:
            self.mmt['toll_cost'] = self.mmt['Toll_Charges_INR'].fillna(0)
        else:
            self.mmt['toll_cost'] = 0
        
        if 'Delivery_Cost_INR' in self.mmt.columns:
            self.mmt['delivery_cost'] = self.mmt['Delivery_Cost_INR'].fillna(
                self.mmt['Delivery_Cost_INR'].median()
            )
        else:
            self.mmt['delivery_cost'] = 500
        
        # Expected fuel cost from distance and efficiency
        self.mmt['expected_fuel_cost'] = (
            self.mmt['distance_km'] / self.mmt['kmpl'].replace(0, 7)
        ) * 100  # Assuming ₹100 per liter
        
        # Total cost estimate
        cost_cols = ['fuel_cost', 'toll_cost', 'delivery_cost']
        available_cost_cols = [c for c in cost_cols if c in self.mmt.columns]
        if available_cost_cols:
            self.mmt['total_cost_estimate'] = self.mmt[available_cost_cols].sum(axis=1)
        else:
            self.mmt['total_cost_estimate'] = 500
        
        print(f"  ✓ Cost features added")
    
    def compute_composite_metrics(self):
        """Compute LPI, CRI, VQI, RRI - the innovative metrics"""
        print("✨ Computing composite metrics (LPI, CRI, VQI, RRI)...")
        
        # Normalize helper function
        def normalize_series(series):
            """Min-max normalize to [0, 1]"""
            if series.std() == 0 or series.max() == series.min():
                return pd.Series([0.5] * len(series), index=series.index)
            return (series - series.min()) / (series.max() - series.min())
        
        # LPI — Logistics Pressure Index
        # LPI = (norm(traffic_delay) + norm(weather_impact)) × priority_weight
        norm_traffic = normalize_series(self.mmt['traffic_delay_min'])
        norm_weather = normalize_series(self.mmt['weather_impact_score'])
        
        self.mmt['LPI'] = (norm_traffic + norm_weather) * self.mmt['priority_weight']
        
        # CRI — Carrier Reliability Index
        # CRI = 1 - carrier_late_rate (higher is better)
        self.mmt['CRI'] = 1 - self.mmt['carrier_late_rate_30d']
        
        # VQI — Vehicle Quality Index
        # VQI = norm(kmpl) - norm(age) - norm(co2)
        norm_kmpl = normalize_series(self.mmt['kmpl'])
        norm_age = normalize_series(self.mmt['vehicle_age_years'])
        norm_co2 = normalize_series(self.mmt['co2_per_km'])
        
        self.mmt['VQI'] = norm_kmpl - norm_age - norm_co2
        
        # RRI — Route Risk Index
        # RRI = 0.6 * norm(traffic) + 0.4 * norm(weather)
        self.mmt['RRI'] = 0.6 * norm_traffic + 0.4 * norm_weather
        
        print(f"  ✓ Composite metrics computed:")
        print(f"    LPI (Logistics Pressure): {self.mmt['LPI'].mean():.3f}")
        print(f"    CRI (Carrier Reliability): {self.mmt['CRI'].mean():.3f}")
        print(f"    VQI (Vehicle Quality): {self.mmt['VQI'].mean():.3f}")
        print(f"    RRI (Route Risk): {self.mmt['RRI'].mean():.3f}")
    
    def remove_leakage(self):
        """Remove post-delivery fields to prevent data leakage"""
        print("🔒 Removing potential data leakage features...")
        
        # Drop columns that contain post-delivery information
        leakage_keywords = ['penalty', 'refund', 'actual', 'rating', 'feedback', 'status']
        
        cols_to_drop = []
        for col in self.mmt.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in leakage_keywords):
                # But keep essential ones for target creation
                if col not in ['is_delayed']:
                    cols_to_drop.append(col)
        
        if cols_to_drop:
            print(f"  Dropping leakage columns: {cols_to_drop}")
            self.mmt.drop(columns=cols_to_drop, errors='ignore', inplace=True)
        
        print(f"  ✓ Leakage protection applied")
    
    def handle_missing_values(self):
        """Imputation strategy: numeric → median, categorical → Unknown"""
        print("🔧 Handling missing values...")
        
        for col in self.mmt.columns:
            if self.mmt[col].dtype in ['float64', 'int64']:
                # Numeric: fill with median
                median_val = self.mmt[col].median()
                self.mmt[col].fillna(median_val, inplace=True)
            else:
                # Categorical: fill with "Unknown"
                self.mmt[col].fillna('Unknown', inplace=True)
        
        print(f"  ✓ Missing values handled")
    
    def get_feature_columns(self):
        """Return list of feature columns for modeling"""
        exclude_cols = ['Order_ID', 'Order_Date', 'is_delayed', 'Customer_Segment',
                       'Priority', 'Product_Category', 'Origin', 'Destination',
                       'Carrier', 'Route', 'Delivery_Status', 'Quality_Issue']
        
        feature_cols = [c for c in self.mmt.columns if c not in exclude_cols]
        
        # Only numeric features for now
        numeric_features = self.mmt[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        return numeric_features
    
    def build_complete_mmt(self):
        """Execute full feature engineering pipeline"""
        print("\n" + "="*60)
        print("🚀 FEATURE ENGINEERING PIPELINE")
        print("="*60 + "\n")
        
        # Step 1: Build base table
        self.build_master_table()
        
        # Step 2: Create target
        self.create_target_variable()
        
        # Step 3: Engineer features
        self.engineer_basic_features()
        self.add_carrier_features()
        self.add_temporal_rolling_features()  # NEW: Temporal intelligence
        self.add_vehicle_features()
        self.add_cost_features()
        
        # Step 4: Compute composite metrics
        self.compute_composite_metrics()
        
        # Step 5: Handle missing & leakage
        self.handle_missing_values()
        self.remove_leakage()
        
        print("\n" + "="*60)
        print(f"✅ MMT COMPLETE: {len(self.mmt)} rows × {len(self.mmt.columns)} columns")
        print("="*60 + "\n")
        
        return self.mmt
    
    def get_X_y(self):
        """Return feature matrix X and target y"""
        if self.mmt is None:
            raise ValueError("Must build MMT first!")
        
        feature_cols = self.get_feature_columns()
        X = self.mmt[feature_cols].copy()
        y = self.mmt['is_delayed'].copy()
        
        # Ensure all features are numeric (critical for XGBoost/SHAP)
        print("  Converting features to numeric types...")
        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = pd.to_numeric(X[col], errors='coerce')
        
        # Fill NaN and ensure consistent float64 dtype
        X = X.fillna(0).astype('float64')
        
        print(f"📊 Features: {len(feature_cols)} columns (all numeric)")
        print(f"📊 Samples: {len(X)} rows")
        print(f"📊 Target distribution: {y.value_counts().to_dict()}")
        
        return X, y, feature_cols
