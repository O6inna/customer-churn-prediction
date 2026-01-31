"""
Customer Churn Prediction

An end-to-end machine learning pipeline for predicting customer churn
in the telecommunications industry.

Modules:
- data_preprocessing: Data loading and cleaning
- feature_engineering: Feature creation and encoding
- model_training: Model training and hyperparameter tuning
- evaluation: Model evaluation and visualization

Author: Obinna Ukanwa
"""

from .data_preprocessing import DataPreprocessor, load_and_preprocess
from .feature_engineering import FeatureEngineer, engineer_features
from .model_training import ChurnModelTrainer
from .evaluation import ModelEvaluator, evaluate_model

__all__ = [
    'DataPreprocessor',
    'load_and_preprocess',
    'FeatureEngineer',
    'engineer_features',
    'ChurnModelTrainer',
    'ModelEvaluator',
    'evaluate_model'
]

__version__ = '1.0.0'
__author__ = 'Obinna Ukanwa'
