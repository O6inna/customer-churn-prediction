#!/usr/bin/env python3
"""
Customer Churn Prediction - Example Usage

This script demonstrates how to use the churn prediction pipeline
to train a model and make predictions.

Author: Obinna Ukanwa
"""

import pandas as pd
from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.model_training import ChurnModelTrainer
from src.evaluation import ModelEvaluator


def main():
    """Run the complete churn prediction pipeline."""
    
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION PIPELINE")
    print("=" * 60)
    
    # Step 1: Load and preprocess data
    print("\n[1/5] Loading and preprocessing data...")
    preprocessor = DataPreprocessor('data/telco_churn.csv')
    df = preprocessor.preprocess()
    print(f"     Loaded {len(df):,} records")
    
    # Step 2: Feature engineering
    print("\n[2/5] Engineering features...")
    engineer = FeatureEngineer(df)
    df_engineered = engineer.engineer_features(scale=True)
    X, y = engineer.prepare_for_modeling()
    print(f"     Created {X.shape[1]} features")
    
    # Step 3: Train models
    print("\n[3/5] Training models...")
    trainer = ChurnModelTrainer(X, y, test_size=0.2, handle_imbalance=True)
    results = trainer.train_all_models()
    print(f"\n     Model Comparison:")
    print(results[['model', 'auc', 'recall', 'precision']].to_string(index=False))
    
    # Step 4: Hyperparameter tuning
    print("\n[4/5] Tuning best model (Gradient Boosting)...")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1]
    }
    best_params, best_score, best_model = trainer.tune_model('gradient_boosting', param_grid)
    print(f"     Best params: {best_params}")
    print(f"     Best CV AUC: {best_score:.4f}")
    
    # Step 5: Final evaluation
    print("\n[5/5] Evaluating final model...")
    y_pred = trainer.predict(trainer.X_test)
    y_prob = trainer.predict_proba(trainer.X_test)
    
    evaluator = ModelEvaluator(trainer.y_test, y_pred, y_prob)
    evaluator.print_metrics()
    
    # Feature importance
    print("\n" + "=" * 60)
    print("TOP 10 IMPORTANT FEATURES")
    print("=" * 60)
    importance = trainer.get_feature_importance(top_n=10)
    print(importance.to_string(index=False))
    
    # Save model
    trainer.save_model('models/churn_model.pkl')
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nModel saved to: models/churn_model.pkl")
    print("Use trainer.predict(X_new) to make predictions on new data.")


if __name__ == "__main__":
    main()
