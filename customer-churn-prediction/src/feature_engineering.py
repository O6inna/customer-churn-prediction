"""
Feature Engineering for Customer Churn Prediction

This module handles feature creation, encoding, and transformation
for the churn prediction pipeline.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


class FeatureEngineer:
    """
    Feature engineering for churn prediction.
    
    Creates new features, encodes categorical variables, and scales numerical features.
    """
    
    SERVICE_COLUMNS = [
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    
    BINARY_COLUMNS = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    
    CATEGORICAL_COLUMNS = [
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaymentMethod'
    ]
    
    NUMERICAL_COLUMNS = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    def __init__(self, df):
        """
        Initialize the feature engineer.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        """
        self.df = df.copy()
        self.scaler = None
        self.feature_names = None
    
    def create_tenure_groups(self):
        """Create tenure group feature."""
        self.df['tenure_group'] = pd.cut(
            self.df['tenure'],
            bins=[0, 12, 24, 48, 72],
            labels=['0-12', '13-24', '25-48', '49+']
        )
        return self
    
    def create_service_count(self):
        """Create total services count feature."""
        def count_services(row):
            count = 0
            for col in self.SERVICE_COLUMNS:
                if col in row.index:
                    if row[col] not in ['No', 'No internet service', 'No phone service']:
                        count += 1
            return count
        
        self.df['total_services'] = self.df.apply(count_services, axis=1)
        return self
    
    def create_avg_charges(self):
        """Create average charges per tenure month."""
        self.df['avg_charges_per_tenure'] = self.df['TotalCharges'] / (self.df['tenure'] + 1)
        return self
    
    def encode_binary(self):
        """Encode binary Yes/No columns."""
        for col in self.BINARY_COLUMNS:
            if col in self.df.columns:
                self.df[col] = (self.df[col] == 'Yes').astype(int)
        
        # Handle gender separately
        if 'gender' in self.df.columns:
            self.df['gender'] = (self.df['gender'] == 'Male').astype(int)
        
        return self
    
    def encode_categorical(self):
        """One-hot encode categorical columns."""
        # Add tenure_group to categorical columns if it exists
        cat_cols = [col for col in self.CATEGORICAL_COLUMNS if col in self.df.columns]
        
        if 'tenure_group' in self.df.columns:
            cat_cols.append('tenure_group')
        
        self.df = pd.get_dummies(self.df, columns=cat_cols, drop_first=True)
        return self
    
    def scale_numerical(self, fit=True):
        """Scale numerical features."""
        num_cols = [col for col in self.NUMERICAL_COLUMNS if col in self.df.columns]
        
        # Add engineered numerical features
        if 'total_services' in self.df.columns:
            num_cols.append('total_services')
        if 'avg_charges_per_tenure' in self.df.columns:
            num_cols.append('avg_charges_per_tenure')
        
        if fit:
            self.scaler = StandardScaler()
            self.df[num_cols] = self.scaler.fit_transform(self.df[num_cols])
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            self.df[num_cols] = self.scaler.transform(self.df[num_cols])
        
        return self
    
    def drop_unnecessary(self, columns=['customerID']):
        """Drop unnecessary columns."""
        cols_to_drop = [col for col in columns if col in self.df.columns]
        self.df = self.df.drop(columns=cols_to_drop)
        return self
    
    def engineer_features(self, scale=True):
        """Run the full feature engineering pipeline."""
        self.drop_unnecessary()
        self.create_tenure_groups()
        self.create_service_count()
        self.create_avg_charges()
        self.encode_binary()
        self.encode_categorical()
        
        if scale:
            self.scale_numerical()
        
        self.feature_names = self.df.columns.tolist()
        return self.df
    
    def get_feature_names(self):
        """Get list of feature names after engineering."""
        return self.feature_names
    
    def prepare_for_modeling(self, target_col='Churn'):
        """
        Prepare data for modeling.
        
        Returns:
        --------
        tuple
            (X, y) - Features and target
        """
        if target_col not in self.df.columns:
            raise ValueError(f"Target column {target_col} not found")
        
        X = self.df.drop(target_col, axis=1)
        y = self.df[target_col]
        
        return X, y


def engineer_features(df, scale=True):
    """
    Convenience function for feature engineering.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    scale : bool
        Whether to scale numerical features
        
    Returns:
    --------
    pd.DataFrame
        Engineered dataframe
    """
    engineer = FeatureEngineer(df)
    return engineer.engineer_features(scale=scale)


if __name__ == "__main__":
    print("Feature Engineering module loaded successfully.")
    print("Use FeatureEngineer class or engineer_features function.")
