# Cloud-Based Insurance Risk Modeling Using Databricks and Azure ML

## Project Overview

An end-to-end cloud-based machine learning project that demonstrates scalable data processing, feature engineering, predictive modeling, experiment tracking, and model registration using Databricks and Azure Machine Learning.

The objective is to predict the probability of an insurance policy generating a claim using 100,000 synthetic commercial insurance records.

## Technology Stack

- Databricks
- PySpark
- Spark SQL
- Delta Lake
- Microsoft Azure Machine Learning
- Azure CLI
- MLflow
- Python
- Scikit-learn
- XGBoost
- Git and GitHub

## Solution Architecture

```text
Databricks
    |
Synthetic Data Generation
    |
PySpark & Spark SQL
    |
Feature Engineering
    |
Delta Lake
    |
CSV Export and Transfer
    |
Azure ML Data Asset
    |
Azure ML Compute Cluster
    |
Logistic Regression & XGBoost
    |
MLflow Experiment Tracking
    |
Model Evaluation and Selection
    |
Azure ML Model Registry
```

## Dataset

The dataset contains 100,000 synthetic insurance policy records with features including:

- State
- Industry
- Annual revenue
- Employee count
- Years in business
- Prior claims
- Insurance premium

The target variable, `has_claim`, indicates whether a policy generates a claim.

## Feature Engineering

PySpark was used to generate additional predictive features:

- Revenue per employee
- Premium per employee
- Business size classification
- Log-transformed annual revenue

The processed dataset was stored in Delta Lake and transferred to Azure ML as a versioned data asset.

## Model Development

Two classification models were developed and evaluated:

- Logistic Regression — interpretable baseline model
- XGBoost — nonlinear challenger model

An 80/20 stratified train-test split was used, with preprocessing incorporated into Scikit-learn pipelines.

Model training was executed on an Azure ML CPU compute cluster using a custom Conda environment and programmatic job submission through Azure CLI.

## Model Performance

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| ROC-AUC | 0.7075 | 0.7045 |
| PR-AUC (Average Precision) | 0.3322 | 0.3273 |
| Accuracy | 83.11% | 83.04% |
| Brier Score | 0.1290 | 0.1295 |

## Model Selection

Logistic Regression was selected as the champion model because it achieved slightly better performance across all evaluated metrics while offering greater interpretability and lower model complexity.

The synthetic target generation process was based on a logistic probability function, which helps explain the baseline model's competitive performance.

The selected model was registered in the Azure ML Model Registry.

## MLOps Capabilities

- Versioned data assets
- Cloud-based compute infrastructure
- Configurable training environments
- Programmatic job submission
- MLflow experiment tracking
- Model artifact management
- Champion-challenger comparison
- Model registration
- Automatic compute cluster scale-down

## Repository Structure

```text
databricks-azure-insurance-ml/
├── insurance_databricks.py
├── train.py
├── conda.yml
├── job.yml
├── .gitignore
└── README.md
```

## Project Screenshots

### 1. Databricks — Spark SQL Analysis

![Databricks Analysis](screenshots/01_databricks_analysis.png)

### 2. Azure ML — Completed Training Job

![Azure ML Training](screenshots/02_azure_ml_training.png)

### 3. MLflow — Logistic Regression Performance

![Logistic Regression](screenshots/03_logistic_regression_metrics.png)

### 4. MLflow — XGBoost Performance

![XGBoost](screenshots/04_xgboost_metrics.png)

### 5. Azure ML — Registered Champion Model

![Model Registration](screenshots/05_registered_model.png)


## Limitations and Future Enhancements

- Replace synthetic data with real-world insurance data.
- Automate data transfer between Databricks and Azure ML.
- Implement hyperparameter optimization.
- Add cross-validation and statistical model comparison.
- Add MLflow model signatures and input examples.
- Deploy the selected model to an inference endpoint.
- Implement model monitoring and drift detection.
- Pin validated dependency versions for reproducibility.

## Author

Max Samadi, Ph.D.

Data Scientist | Machine Learning | Artificial Intelligence | Cloud Analytics