"""
Model Evaluation for Customer Churn Prediction

This module handles model evaluation, metrics calculation,
and visualization of results.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)


class ModelEvaluator:
    """
    Model evaluation for churn prediction.
    
    Provides comprehensive evaluation metrics and visualizations.
    """
    
    def __init__(self, y_true, y_pred, y_prob=None):
        """
        Initialize the evaluator.
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        y_prob : array-like, optional
            Predicted probabilities
        """
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.y_prob = np.array(y_prob) if y_prob is not None else None
    
    def calculate_metrics(self):
        """
        Calculate all evaluation metrics.
        
        Returns:
        --------
        dict
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(self.y_true, self.y_pred),
            'precision': precision_score(self.y_true, self.y_pred),
            'recall': recall_score(self.y_true, self.y_pred),
            'f1_score': f1_score(self.y_true, self.y_pred),
        }
        
        if self.y_prob is not None:
            metrics['auc'] = roc_auc_score(self.y_true, self.y_prob)
        
        return metrics
    
    def print_metrics(self):
        """Print formatted metrics."""
        metrics = self.calculate_metrics()
        
        print("=" * 40)
        print("MODEL EVALUATION METRICS")
        print("=" * 40)
        
        for metric, value in metrics.items():
            print(f"{metric.upper():12s}: {value:.4f}")
    
    def get_classification_report(self):
        """Get sklearn classification report."""
        return classification_report(self.y_true, self.y_pred)
    
    def get_confusion_matrix(self):
        """Get confusion matrix."""
        return confusion_matrix(self.y_true, self.y_pred)
    
    def plot_confusion_matrix(self, labels=['No Churn', 'Churn'], figsize=(8, 6)):
        """
        Plot confusion matrix heatmap.
        
        Parameters:
        -----------
        labels : list
            Class labels
        figsize : tuple
            Figure size
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        cm = self.get_confusion_matrix()
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels, ax=ax
        )
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        plt.tight_layout()
        
        return fig
    
    def plot_roc_curve(self, figsize=(8, 6)):
        """
        Plot ROC curve.
        
        Returns:
        --------
        matplotlib.figure.Figure
        """
        if self.y_prob is None:
            raise ValueError("Probabilities required for ROC curve")
        
        fpr, tpr, thresholds = roc_curve(self.y_true, self.y_prob)
        auc_score = roc_auc_score(self.y_true, self.y_prob)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(fpr, tpr, color='#3498db', lw=2, label=f'AUC = {auc_score:.4f}')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        plt.tight_layout()
        
        return fig
    
    def plot_precision_recall_curve(self, figsize=(8, 6)):
        """
        Plot precision-recall curve.
        
        Returns:
        --------
        matplotlib.figure.Figure
        """
        if self.y_prob is None:
            raise ValueError("Probabilities required for PR curve")
        
        precision, recall, thresholds = precision_recall_curve(self.y_true, self.y_prob)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(recall, precision, color='#2ecc71', lw=2)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_all(self, figsize=(14, 5)):
        """
        Plot confusion matrix and ROC curve side by side.
        
        Returns:
        --------
        matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Confusion Matrix
        cm = self.get_confusion_matrix()
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'],
            ax=axes[0]
        )
        axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Actual')
        axes[0].set_xlabel('Predicted')
        
        # ROC Curve
        if self.y_prob is not None:
            fpr, tpr, _ = roc_curve(self.y_true, self.y_prob)
            auc_score = roc_auc_score(self.y_true, self.y_prob)
            
            axes[1].plot(fpr, tpr, color='#3498db', lw=2, label=f'AUC = {auc_score:.4f}')
            axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
            axes[1].set_xlim([0, 1])
            axes[1].set_ylim([0, 1.05])
            axes[1].set_xlabel('False Positive Rate')
            axes[1].set_ylabel('True Positive Rate')
            axes[1].set_title('ROC Curve', fontsize=14, fontweight='bold')
            axes[1].legend(loc='lower right')
        
        plt.tight_layout()
        return fig
    
    def get_threshold_analysis(self, thresholds=None):
        """
        Analyze metrics at different probability thresholds.
        
        Parameters:
        -----------
        thresholds : list, optional
            Thresholds to evaluate
            
        Returns:
        --------
        pd.DataFrame
            Metrics at each threshold
        """
        if self.y_prob is None:
            raise ValueError("Probabilities required for threshold analysis")
        
        if thresholds is None:
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        
        results = []
        for thresh in thresholds:
            y_pred_thresh = (self.y_prob >= thresh).astype(int)
            
            results.append({
                'threshold': thresh,
                'precision': precision_score(self.y_true, y_pred_thresh),
                'recall': recall_score(self.y_true, y_pred_thresh),
                'f1_score': f1_score(self.y_true, y_pred_thresh),
                'predicted_positive_rate': y_pred_thresh.mean()
            })
        
        return pd.DataFrame(results)


def evaluate_model(y_true, y_pred, y_prob=None):
    """
    Convenience function to evaluate a model.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_prob : array-like, optional
        Predicted probabilities
        
    Returns:
    --------
    dict
        Evaluation metrics
    """
    evaluator = ModelEvaluator(y_true, y_pred, y_prob)
    return evaluator.calculate_metrics()


if __name__ == "__main__":
    print("Model Evaluation module loaded successfully.")
    print("Use ModelEvaluator class or evaluate_model function.")
