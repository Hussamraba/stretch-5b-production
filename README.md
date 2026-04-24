# Module 5 Week B — Integration: Model Comparison & Decision Memo

This project compares multiple classification models for Petra Telecom churn prediction using a reproducible evaluation pipeline.

## What this script does

The script:

- loads and preprocesses the telecom churn dataset
- builds 6 model pipelines
- runs 5-fold stratified cross-validation
- saves a comparison table
- plots PR curves for the top 3 models
- plots calibration curves for the top 3 models
- saves the best model
- logs experiment results
- finds one example where a tree-based model and a linear model disagree
- includes challenge extensions for threshold optimization, permutation importance, and a config-driven model selection framework

## Models compared

- Dummy
- Logistic Regression (default)
- Logistic Regression (balanced)
- Decision Tree (max_depth=5)
- Random Forest (default)
- Random Forest (balanced)

## How to run

```bash
pip install -r requirements.txt
python model_comparison.py


# Model Comparison CLI

A production-ready command-line script for comparing machine learning models on the telecom churn dataset.

