"""
Model Training for Customer Churn Prediction

This module handles model training, hyperparameter tuning,
and model selection for churn prediction.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib


class ChurnModelTrainer:
    """
    Model trainer for churn prediction.
    
    Supports multiple algorithms, handles class imbalance,
    and performs hyperparameter tuning.
    """
    
    MODELS = {
        'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
        'random_forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'gradient_boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
    }
    
    def __init__(self, X, y, test_size=0.2, handle_imbalance=True):
        """
        Initialize the model trainer.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        y : pd.Series
            Target
        test_size : float
            Test set proportion
        handle_imbalance : bool
            Whether to use SMOTE for class imbalance
        """
        self.X = X
        self.y = y
        self.test_size = test_size
        self.handle_imbalance = handle_imbalance
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_balanced = None
        self.y_train_balanced = None
        
        self.best_model = None
        self.best_model_name = None
        self.results = []
        
        self._split_data()
    
    def _split_data(self):
        """Split data into train and test sets."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=self.test_size, random_state=42, stratify=self.y
        )
        
        if self.handle_imbalance:
            smote = SMOTE(random_state=42)
            self.X_train_balanced, self.y_train_balanced = smote.fit_resample(
                self.X_train, self.y_train
            )
        else:
            self.X_train_balanced = self.X_train
            self.y_train_balanced = self.y_train
        
        print(f"Train size: {len(self.X_train)}")
        print(f"Test size: {len(self.X_test)}")
        if self.handle_imbalance:
            print(f"Balanced train size: {len(self.X_train_balanced)}")
    
    def train_model(self, model_name):
        """
        Train a specific model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model (logistic_regression, random_forest, gradient_boosting)
            
        Returns:
        --------
        dict
            Model performance metrics
        """
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = self.MODELS[model_name]
        model.fit(self.X_train_balanced, self.y_train_balanced)
        
        # Predict
        y_pred = model.predict(self.X_test)
        y_prob = model.predict_proba(self.X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'model': model_name,
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1_score': f1_score(self.y_test, y_pred),
            'auc': roc_auc_score(self.y_test, y_prob)
        }
        
        self.results.append(metrics)
        return metrics, model
    
    def train_all_models(self):
        """Train all available models and compare."""
        trained_models = {}
        
        for model_name in self.MODELS:
            print(f"\nTraining {model_name}...")
            metrics, model = self.train_model(model_name)
            trained_models[model_name] = model
            print(f"  AUC: {metrics['auc']:.4f}")
        
        # Find best model by AUC
        results_df = pd.DataFrame(self.results)
        best_idx = results_df['auc'].idxmax()
        self.best_model_name = results_df.loc[best_idx, 'model']
        self.best_model = trained_models[self.best_model_name]
        
        print(f"\nBest model: {self.best_model_name}")
        return results_df
    
    def tune_model(self, model_name, param_grid, cv=5):
        """
        Tune hyperparameters using GridSearchCV.
        
        Parameters:
        -----------
        model_name : str
            Model to tune
        param_grid : dict
            Hyperparameter grid
        cv : int
            Number of cross-validation folds
            
        Returns:
        --------
        tuple
            (best_params, best_score, best_model)
        """
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = self.MODELS[model_name]
        
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1, verbose=1
        )
        grid_search.fit(self.X_train_balanced, self.y_train_balanced)
        
        self.best_model = grid_search.best_estimator_
        self.best_model_name = f"{model_name}_tuned"
        
        return grid_search.best_params_, grid_search.best_score_, grid_search.best_estimator_
    
    def get_feature_importance(self, top_n=15):
        """
        Get feature importance from the best model.
        
        Parameters:
        -----------
        top_n : int
            Number of top features to return
            
        Returns:
        --------
        pd.DataFrame
            Feature importance dataframe
        """
        if self.best_model is None:
            raise ValueError("No model trained yet")
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importance = np.abs(self.best_model.coef_[0])
        else:
            raise ValueError("Model doesn't have feature importance")
        
        feature_importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance.head(top_n)
    
    def save_model(self, filepath):
        """Save the best model to a file."""
        if self.best_model is None:
            raise ValueError("No model to save")
        
        joblib.dump(self.best_model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a model from a file."""
        self.best_model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return self.best_model
    
    def predict(self, X):
        """Make predictions with the best model."""
        if self.best_model is None:
            raise ValueError("No model trained")
        return self.best_model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if self.best_model is None:
            raise ValueError("No model trained")
        return self.best_model.predict_proba(X)[:, 1]


if __name__ == "__main__":
    print("Model Training module loaded successfully.")
    print("Use ChurnModelTrainer class for training churn prediction models.")
