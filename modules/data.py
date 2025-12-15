"""
Data Module - Contract Validation, Loading & Quality Checks
Handles safe loading of all CSVs with schema validation using Pandera
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import pandera as pa
from pandera import Column, DataFrameSchema, Check
warnings.filterwarnings('ignore')


class DataLoader:
    """Centralized data loading with validation"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.schemas = self._define_schemas()
        
    def _define_schemas(self):
        """Define expected schemas for validation"""
        return {
            'orders': {
                'required_cols': ['Order_ID', 'Order_Date', 'Customer_Segment', 'Priority', 
                                'Product_Category', 'Order_Value_INR', 'Origin', 'Destination'],
                'dtypes': {'Order_ID': str, 'Order_Value_INR': float}
            },
            'delivery_performance': {
                'required_cols': ['Order_ID', 'Carrier', 'Promised_Delivery_Days', 
                                'Actual_Delivery_Days', 'Delivery_Status', 'Customer_Rating'],
                'dtypes': {'Order_ID': str, 'Promised_Delivery_Days': float, 
                          'Actual_Delivery_Days': float}
            },
            'routes_distance': {
                'required_cols': ['Order_ID', 'Distance_KM', 'Fuel_Consumption_L', 
                                'Toll_Charges_INR', 'Traffic_Delay_Minutes'],
                'dtypes': {'Order_ID': str, 'Distance_KM': float, 'Traffic_Delay_Minutes': float}
            },
            'vehicle_fleet': {
                'required_cols': ['Vehicle_ID', 'Vehicle_Type', 'Fuel_Efficiency_KM_per_L', 
                                'Age_Years', 'CO2_Emissions_Kg_per_KM'],
                'dtypes': {'Vehicle_ID': str, 'Fuel_Efficiency_KM_per_L': float}
            },
            'cost_breakdown': {
                'required_cols': ['Order_ID', 'Fuel_Cost', 'Labor_Cost', 'Vehicle_Maintenance'],
                'dtypes': {'Order_ID': str, 'Fuel_Cost': float}
            },
            'customer_feedback': {
                'required_cols': ['Order_ID', 'Rating', 'Would_Recommend'],
                'dtypes': {'Order_ID': str, 'Rating': int}
            },
            'warehouse_inventory': {
                'required_cols': ['Warehouse_ID', 'Location', 'Product_Category', 'Current_Stock_Units'],
                'dtypes': {'Warehouse_ID': str, 'Current_Stock_Units': float}
            }
        }
    
    def load_csv(self, filename: str, validate: bool = True):
        """Safe CSV loading with validation"""
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Load CSV
        df = pd.read_csv(filepath)
        
        # Get dataset name (without .csv)
        dataset_name = filename.replace('.csv', '')
        
        # Validate schema if enabled
        if validate and dataset_name in self.schemas:
            self._validate_schema(df, dataset_name)
        
        return df
    
    def _validate_schema(self, df: pd.DataFrame, dataset_name: str):
        """Validate dataframe against expected schema"""
        schema = self.schemas[dataset_name]
        
        # Check required columns
        missing_cols = set(schema['required_cols']) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns in {dataset_name}: {missing_cols}")
        
        # Validate data types (basic check)
        for col, dtype in schema['dtypes'].items():
            if col in df.columns:
                try:
                    if dtype == str:
                        df[col] = df[col].astype(str)
                    elif dtype == float:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                    elif dtype == int:
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
                except Exception as e:
                    print(f"Warning: Could not convert {col} to {dtype} in {dataset_name}")
    
    def load_all_datasets(self):
        """Load all datasets and return as dictionary"""
        datasets = {}
        
        files = ['orders.csv', 'delivery_performance.csv', 'routes_distance.csv',
                'vehicle_fleet.csv', 'cost_breakdown.csv', 'customer_feedback.csv',
                'warehouse_inventory.csv']
        
        for file in files:
            try:
                key = file.replace('.csv', '')
                datasets[key] = self.load_csv(file)
                print(f"✓ Loaded {file}: {len(datasets[key])} rows")
            except Exception as e:
                print(f"✗ Error loading {file}: {str(e)}")
                datasets[key] = None
        
        return datasets
    
    def validate_contracts(self, datasets: dict):
        """Comprehensive data quality checks"""
        report = {
            'dataset': [],
            'rows': [],
            'columns': [],
            'missing_pct': [],
            'duplicates': [],
            'status': []
        }
        
        for name, df in datasets.items():
            if df is None:
                continue
                
            total_cells = df.shape[0] * df.shape[1]
            missing_cells = df.isnull().sum().sum()
            missing_pct = (missing_cells / total_cells * 100) if total_cells > 0 else 0
            
            duplicates = 0
            if 'Order_ID' in df.columns:
                duplicates = df['Order_ID'].duplicated().sum()
            
            status = '✓ OK' if missing_pct < 20 and duplicates == 0 else '⚠ Warning'
            
            report['dataset'].append(name)
            report['rows'].append(df.shape[0])
            report['columns'].append(df.shape[1])
            report['missing_pct'].append(f"{missing_pct:.2f}%")
            report['duplicates'].append(duplicates)
            report['status'].append(status)
        
        return pd.DataFrame(report)


# ═══════════════════════════════════════════════════════════════
# PANDERA DATA CONTRACTS - Strict Schema Validation
# ═══════════════════════════════════════════════════════════════

class DataContracts:
    """Pandera-based schema validation for all datasets"""
    
    @staticmethod
    def get_orders_schema():
        """Orders dataset schema with strict validation"""
        return DataFrameSchema({
            'Order_ID': Column(str, nullable=False, unique=True),
            'Order_Date': Column(str, nullable=False),  # Will be converted to datetime
            'Customer_Segment': Column(str, nullable=False, 
                checks=Check.isin(['Individual', 'SMB', 'Enterprise'])),
            'Priority': Column(str, nullable=False,
                checks=Check.isin(['Express', 'Standard', 'Economy'])),
            'Product_Category': Column(str, nullable=False),
            'Order_Value_INR': Column(float, nullable=False,
                checks=[Check.greater_than_or_equal_to(0), Check.less_than(1000000)]),
            'Origin': Column(str, nullable=False),
            'Destination': Column(str, nullable=False),
        }, strict=False)  # Allow extra columns
    
    @staticmethod
    def get_delivery_performance_schema():
        """Delivery performance schema with leakage detection"""
        return DataFrameSchema({
            'Order_ID': Column(str, nullable=False),
            'Carrier': Column(str, nullable=False),
            'Promised_Delivery_Days': Column(float, nullable=False,
                checks=[Check.greater_than_or_equal_to(0), Check.less_than(30)]),
            'Actual_Delivery_Days': Column(float, nullable=False,
                checks=[Check.greater_than_or_equal_to(0), Check.less_than(60)]),
            'Delivery_Status': Column(str, nullable=False),
            'Customer_Rating': Column(float, nullable=True,
                checks=[Check.greater_than_or_equal_to(1), Check.less_than_or_equal_to(5)]),
        }, strict=False)
    
    @staticmethod
    def get_routes_distance_schema():
        """Routes distance schema with range validation"""
        return DataFrameSchema({
            'Order_ID': Column(str, nullable=False),
            'Distance_KM': Column(float, nullable=False,
                checks=[Check.greater_than(0), Check.less_than(5000)]),
            'Fuel_Consumption_L': Column(float, nullable=True,
                checks=Check.greater_than_or_equal_to(0)),
            'Toll_Charges_INR': Column(float, nullable=True,
                checks=Check.greater_than_or_equal_to(0)),
            'Traffic_Delay_Minutes': Column(float, nullable=True,
                checks=[Check.greater_than_or_equal_to(0), Check.less_than(1440)]),
        }, strict=False)
    
    @staticmethod
    def get_vehicle_fleet_schema():
        """Vehicle fleet schema"""
        return DataFrameSchema({
            'Vehicle_ID': Column(str, nullable=False),
            'Vehicle_Type': Column(str, nullable=False),
            'Fuel_Efficiency_KM_per_L': Column(float, nullable=False,
                checks=[Check.greater_than(0), Check.less_than(50)]),
            'Age_Years': Column(float, nullable=True,
                checks=[Check.greater_than_or_equal_to(0), Check.less_than(30)]),
            'CO2_Emissions_Kg_per_KM': Column(float, nullable=True,
                checks=[Check.greater_than_or_equal_to(0), Check.less_than(5)]),
        }, strict=False)
    
    @staticmethod
    def get_cost_breakdown_schema():
        """Cost breakdown schema"""
        return DataFrameSchema({
            'Order_ID': Column(str, nullable=False),
            'Fuel_Cost': Column(float, nullable=True,
                checks=Check.greater_than_or_equal_to(0)),
            'Labor_Cost': Column(float, nullable=True,
                checks=Check.greater_than_or_equal_to(0)),
            'Vehicle_Maintenance': Column(float, nullable=True,
                checks=Check.greater_than_or_equal_to(0)),
        }, strict=False)
    
    @staticmethod
    def get_customer_feedback_schema():
        """Customer feedback schema"""
        return DataFrameSchema({
            'Order_ID': Column(str, nullable=False),
            'Rating': Column(int, nullable=True,
                checks=[Check.greater_than_or_equal_to(1), Check.less_than_or_equal_to(5)]),
            'Would_Recommend': Column(str, nullable=True,
                checks=Check.isin(['Yes', 'No'])),
        }, strict=False)
    
    @staticmethod
    def get_warehouse_inventory_schema():
        """Warehouse inventory schema"""
        return DataFrameSchema({
            'Warehouse_ID': Column(str, nullable=False),
            'Location': Column(str, nullable=False),
            'Product_Category': Column(str, nullable=False),
            'Current_Stock_Units': Column(float, nullable=False,
                checks=Check.greater_than_or_equal_to(0)),
        }, strict=False)
    
    @staticmethod
    def validate_dataset(df: pd.DataFrame, schema_name: str, strict: bool = True):
        """
        Validate dataset against its schema
        
        Args:
            df: DataFrame to validate
            schema_name: Name of the schema (e.g., 'orders', 'delivery_performance')
            strict: If True, raise exception on failure; if False, return report
        
        Returns:
            Tuple (is_valid: bool, errors: list)
        """
        schema_map = {
            'orders': DataContracts.get_orders_schema(),
            'delivery_performance': DataContracts.get_delivery_performance_schema(),
            'routes_distance': DataContracts.get_routes_distance_schema(),
            'vehicle_fleet': DataContracts.get_vehicle_fleet_schema(),
            'cost_breakdown': DataContracts.get_cost_breakdown_schema(),
            'customer_feedback': DataContracts.get_customer_feedback_schema(),
            'warehouse_inventory': DataContracts.get_warehouse_inventory_schema(),
        }
        
        if schema_name not in schema_map:
            return True, []  # No schema defined, skip validation
        
        schema = schema_map[schema_name]
        
        try:
            schema.validate(df, lazy=True)
            return True, []
        except pa.errors.SchemaErrors as e:
            errors = []
            for err in e.failure_cases.itertuples():
                errors.append({
                    'schema': schema_name,
                    'column': err.column,
                    'check': err.check,
                    'failure_cases': err.failure_case
                })
            
            if strict:
                print(f"\n❌ Schema validation failed for {schema_name}:")
                for err in errors[:5]:  # Show first 5 errors
                    print(f"  - Column '{err['column']}': {err['check']}")
                print(f"\n  Total {len(errors)} validation errors found.")
                raise ValueError(f"Schema validation failed for {schema_name}")
            else:
                return False, errors
        except Exception as e:
            if strict:
                raise
            return False, [{'error': str(e)}]
    
    @staticmethod
    def validate_all_datasets(datasets: dict, strict: bool = False):
        """
        Validate all datasets and return comprehensive report
        
        Args:
            datasets: Dictionary of dataset_name -> DataFrame
            strict: If True, raise exception on any failure
        
        Returns:
            DataFrame with validation report
        """
        print("\n🔒 Running Pandera Data Contract Validation...")
        
        results = []
        all_valid = True
        
        for name, df in datasets.items():
            if df is None:
                continue
            
            is_valid, errors = DataContracts.validate_dataset(df, name, strict=False)
            
            results.append({
                'Dataset': name,
                'Rows': len(df),
                'Valid': '✅ Pass' if is_valid else '❌ Fail',
                'Error_Count': len(errors),
                'Status': 'OK' if is_valid else 'VALIDATION_FAILED'
            })
            
            if not is_valid:
                all_valid = False
                print(f"  ❌ {name}: {len(errors)} validation errors")
        
        report_df = pd.DataFrame(results)
        
        if all_valid:
            print("  ✅ All datasets passed validation!")
        else:
            print(f"  ⚠️  {(report_df['Valid'] == '❌ Fail').sum()} dataset(s) failed validation")
            if strict:
                raise ValueError("Data contract validation failed. Fix data quality issues before proceeding.")
        
        return report_df, all_valid


class DataQualityAnalyzer:
    """In-depth data quality analysis"""
    
    @staticmethod
    def analyze_completeness(df: pd.DataFrame, name: str = 'Dataset'):
        """Analyze column-wise completeness"""
        completeness = pd.DataFrame({
            'Column': df.columns,
            'Non_Null_Count': df.count(),
            'Null_Count': df.isnull().sum(),
            'Completeness_%': ((df.count() / len(df)) * 100).round(2),
            'Data_Type': df.dtypes.astype(str)
        })
        
        completeness = completeness.sort_values('Completeness_%', ascending=True)
        return completeness
    
    @staticmethod
    def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5):
        """Detect outliers using IQR method"""
        if not pd.api.types.is_numeric_dtype(series):
            return pd.Series([False] * len(series))
        
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        return (series < lower_bound) | (series > upper_bound)
    
    @staticmethod
    def generate_data_dictionary(datasets: dict):
        """Generate comprehensive data dictionary"""
        dictionary = {
            'Dataset': [],
            'Column': [],
            'Type': [],
            'Sample_Values': [],
            'Unique_Count': [],
            'Description': []
        }
        
        descriptions = {
            'Order_ID': 'Unique order identifier',
            'Order_Date': 'Date when order was placed',
            'Customer_Segment': 'Customer type: Individual/SMB/Enterprise',
            'Priority': 'Delivery priority: Express/Standard/Economy',
            'Carrier': 'Logistics carrier name',
            'Distance_KM': 'Route distance in kilometers',
            'Traffic_Delay_Minutes': 'Expected traffic delay',
            'Weather_Impact': 'Weather-related risk',
            'Fuel_Efficiency_KM_per_L': 'Vehicle fuel efficiency',
            'CO2_Emissions_Kg_per_KM': 'CO2 emissions per kilometer'
        }
        
        for ds_name, df in datasets.items():
            if df is None:
                continue
            for col in df.columns:
                dictionary['Dataset'].append(ds_name)
                dictionary['Column'].append(col)
                dictionary['Type'].append(str(df[col].dtype))
                
                # Sample values
                sample = df[col].dropna().head(3).tolist()
                dictionary['Sample_Values'].append(str(sample)[:50])
                
                # Unique count
                dictionary['Unique_Count'].append(df[col].nunique())
                
                # Description
                dictionary['Description'].append(descriptions.get(col, 'N/A'))
        
        return pd.DataFrame(dictionary)


def get_data_summary(datasets: dict):
    """Quick summary of all loaded datasets"""
    summary = []
    for name, df in datasets.items():
        if df is not None:
            summary.append({
                'Dataset': name,
                'Rows': len(df),
                'Columns': len(df.columns),
                'Memory_MB': df.memory_usage(deep=True).sum() / (1024**2)
            })
    return pd.DataFrame(summary)
