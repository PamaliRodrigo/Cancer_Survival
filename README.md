# Breast Cancer Survival Analysis

A machine learning project for predicting breast cancer patient outcomes using classification and regression models.

## Problem Statement

This project analyzes breast cancer patient data to:
1. **Classification**: Predict patient mortality status (Alive/Dead)
2. **Regression**: Predict survival months for patients

## Dataset

- **Source**: `data/raw/breastCancer_dataset.csv`
- **Features**: Patient demographics, tumor characteristics, staging information
- **Key variables**: Age, Tumor Size, T/N/A Stage, Estrogen/Progesterone Status, etc.

## Project Structure

```
CancerSurvival/
├── data/
│   ├── raw/                    # Original dataset
│   │   └── breastCancer_dataset.csv
│   └── processed/              # Cleaned datasets (generated)
│       ├── classification_dataset.csv
│       └── regression_dataset.csv
├── notebooks/
│   ├── 01_preprocessing.ipynb      # Data cleaning & feature engineering
│   ├── 02_classification.ipynb     # Classification models (LR, KNN, NB)
│   └── 03_regression_ensemble.ipynb # Regression & ensemble models
├── models/                     # Saved trained models
├── requirements.txt
└── README.md
```

## Models Used

### Classification (Mortality Prediction)
- **Logistic Regression** - Baseline linear classifier
- **K-Nearest Neighbors** - With hyperparameter tuning via GridSearchCV
- **Gaussian Naive Bayes** - Probabilistic classifier
- **Voting Ensemble** - Combines NB + LR with soft voting

### Regression (Survival Months Prediction)
- **Decision Tree Regressor** - Full tree and pruned (max_depth=4)

## How to Run

### 1. Setup Environment

```bash
# Create virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Notebooks in Order

1. **Preprocessing** (`01_preprocessing.ipynb`)
   - Cleans and preprocesses the raw data
   - Handles missing values and outliers
   - Encodes categorical variables
   - Outputs: `classification_dataset.csv` and `regression_dataset.csv`

2. **Classification** (`02_classification.ipynb`)
   - Trains and evaluates classification models
   - Performs hyperparameter tuning for KNN
   - Compares model performance
   - Outputs: `classification_model.pkl`

3. **Regression & Ensemble** (`03_regression_ensemble.ipynb`)
   - Trains Decision Tree Regressor for survival prediction
   - Builds Voting Ensemble classifier
   - Outputs: `regression_model.pkl`, `ensemble_classifier.pkl`

## Results

| Task | Best Model | Metric |
|------|-----------|--------|
| Classification | Logistic Regression | Accuracy: ~85% |
| Regression | Pruned Decision Tree | R²: varies by data |

## Key Findings

- Tumor size, regional node involvement, and hormone receptor status are strong predictors
- Ensemble methods can improve classification stability
- Pruned decision trees prevent overfitting while maintaining interpretability

## Future Improvements

- Add more advanced models (Random Forest, XGBoost, Neural Networks)
- Implement cross-validation for more robust evaluation
- Add feature importance analysis
- Create a prediction API/web interface
- Handle class imbalance with SMOTE or class weights

## Author

Pamali Rodrigo
