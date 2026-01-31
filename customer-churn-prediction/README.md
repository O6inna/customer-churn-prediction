# Customer Churn Prediction

An end-to-end machine learning pipeline for predicting customer churn in the telecommunications industry.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Overview

Customer churn (when customers stop using a service) is a critical business problem. Acquiring new customers costs 5-7x more than retaining existing ones. This project builds a predictive model to identify at-risk customers, enabling proactive retention strategies.

### Key Results

| Metric | Score |
|--------|-------|
| **AUC** | 0.85 |
| **Recall** | 78.5% |
| **Precision** | 67.3% |
| **F1-Score** | 72.5% |

## 🔍 Key Insights

1. **Tenure is Critical**: Churned customers average 18 months vs 38 months for retained customers
2. **Contract Type Matters**: Month-to-month contracts have 42.7% churn vs 2.8% for two-year contracts
3. **Fiber Optic Paradox**: Premium customers churn most (41.8%) - high price without perceived value
4. **Payment Method**: Electronic check users churn 3x more than auto-pay customers
5. **Services Create Stickiness**: Customers without add-on services churn 40%+ more

## 📊 Dataset

- **Source**: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size**: 7,043 customers × 21 features
- **Target**: Binary classification (Churn: Yes/No)
- **Imbalance**: 26.5% churn rate

### Features

| Category | Features |
|----------|----------|
| **Demographics** | gender, SeniorCitizen, Partner, Dependents |
| **Account** | tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| **Services** | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |

## 🛠️ Methodology

### 1. Exploratory Data Analysis
- Distribution analysis
- Correlation analysis
- Churn rate by segment

### 2. Feature Engineering
- Tenure grouping (0-12, 13-24, 25-48, 49+ months)
- Total services count
- Average charges per tenure month

### 3. Model Training
- Handled class imbalance with SMOTE
- Compared: Logistic Regression, Random Forest, Gradient Boosting
- Selected Gradient Boosting for best performance

### 4. Hyperparameter Tuning
- GridSearchCV with 5-fold cross-validation
- Optimized: n_estimators, max_depth, learning_rate, subsample

## 📁 Project Structure

```
customer-churn-prediction/
├── main.py                 # Run the complete pipeline
├── notebooks/
│   └── churn_prediction.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── evaluation.py
├── data/
│   └── telco_churn.csv
├── models/
│   ├── churn_model.pkl
│   └── scaler.pkl
├── outputs/
│   └── *.png (generated plots)
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/o6inna/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python main.py
```

### Run the Notebook

```bash
jupyter notebook notebooks/churn_prediction.ipynb
```

### Make Predictions

```python
import joblib
import pandas as pd

# Load model
model = joblib.load('models/churn_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Predict
prediction = model.predict(X_new)
probability = model.predict_proba(X_new)[:, 1]
```

## 📈 Feature Importance

Top predictive features:

1. **tenure** (0.23) - Longer tenure = lower churn
2. **MonthlyCharges** (0.15) - Higher charges = higher churn
3. **TotalCharges** (0.12)
4. **Contract_Month-to-month** (0.11)
5. **InternetService_Fiber optic** (0.08)

## 💼 Business Recommendations

1. **Focus on First 12 Months**: Implement intensive onboarding with check-ins at 30, 60, 90 days
2. **Incentivize Long Contracts**: Offer 15-20% discount for annual/biennial contracts
3. **Review Fiber Pricing**: Premium customers churning suggests value perception issue
4. **Promote Auto-Pay**: Offer small discount to reduce electronic check usage
5. **Bundle Services**: Free trials for Tech Support/Online Security to increase stickiness

### Estimated Impact

Targeting top 20% high-risk customers could:
- Reduce churn by 15-20%
- Save ~$300,000/year in customer acquisition costs

## 🔧 Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
imbalanced-learn>=0.9.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
joblib>=1.1.0
```

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 👤 Author

**Obinna Ukanwa**

- GitHub: [@o6inna](https://github.com/o6inna)
- Email: thiago11ukanwa@gmail.com

## 🙏 Acknowledgments

- Dataset: [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Inspired by real-world churn prediction challenges in telecommunications
