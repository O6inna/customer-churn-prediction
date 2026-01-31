"""
Data Preprocessing for Customer Churn Prediction

This module handles data loading, cleaning, and preprocessing
for the churn prediction pipeline.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np


class DataPreprocessor:
    """
    Data preprocessing for churn prediction.
    
    Handles missing values, data type conversions, and basic cleaning.
    """
    
    def __init__(self, filepath):
        """
        Initialize the preprocessor.
        
        Parameters:
        -----------
        filepath : str
            Path to the CSV file
        """
        self.filepath = filepath
        self.df = None
        self.original_shape = None
    
    def load_data(self):
        """Load the dataset."""
        self.df = pd.read_csv(self.filepath)
        self.original_shape = self.df.shape
        print(f"Loaded dataset: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self
    
    def get_info(self):
        """Get dataset information."""
        info = {
            'shape': self.df.shape,
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'missing': self.df.isnull().sum().to_dict(),
            'missing_pct': (self.df.isnull().sum() / len(self.df) * 100).to_dict()
        }
        return info
    
    def handle_missing_values(self):
        """Handle missing values in the dataset."""
        # TotalCharges has some blank values that need to be converted
        if 'TotalCharges' in self.df.columns:
            self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')
            # Fill with 0 for new customers (tenure = 0)
            self.df['TotalCharges'].fillna(0, inplace=True)
        
        print(f"Missing values handled. Remaining nulls: {self.df.isnull().sum().sum()}")
        return self
    
    def check_duplicates(self):
        """Check and report duplicates."""
        duplicates = self.df.duplicated().sum()
        print(f"Duplicate rows: {duplicates}")
        return duplicates
    
    def remove_duplicates(self):
        """Remove duplicate rows."""
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        after = len(self.df)
        print(f"Removed {before - after} duplicate rows")
        return self
    
    def get_target_distribution(self, target_col='Churn'):
        """Get the distribution of the target variable."""
        if target_col not in self.df.columns:
            raise ValueError(f"Column {target_col} not found")
        
        counts = self.df[target_col].value_counts()
        percentages = self.df[target_col].value_counts(normalize=True) * 100
        
        dist = pd.DataFrame({
            'count': counts,
            'percentage': percentages
        })
        return dist
    
    def preprocess(self):
        """Run the full preprocessing pipeline."""
        self.load_data()
        self.handle_missing_values()
        self.remove_duplicates()
        return self.df
    
    def get_numerical_columns(self):
        """Get list of numerical columns."""
        return self.df.select_dtypes(include=[np.number]).columns.tolist()
    
    def get_categorical_columns(self):
        """Get list of categorical columns."""
        return self.df.select_dtypes(include=['object']).columns.tolist()


def load_and_preprocess(filepath):
    """
    Convenience function to load and preprocess data.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Preprocessed dataframe
    """
    preprocessor = DataPreprocessor(filepath)
    return preprocessor.preprocess()


if __name__ == "__main__":
    print("Data Preprocessing module loaded successfully.")
    print("Use DataPreprocessor class or load_and_preprocess function.")
