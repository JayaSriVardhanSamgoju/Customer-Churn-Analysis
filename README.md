# Customer Churn Analysis and Prediction System

An end-to-end Machine Learning project that predicts whether a customer is likely to churn from a telecommunications provider based on customer demographics, account settings, product details, and billing history. 

This project trains multiple classifiers, compares performance metrics, and serves predictions via an interactive, portfolio-grade **Streamlit Web Application** complete with customer risk calculators, analytical dashboards, and custom business retention playbooks.

### Developer Information
- **Author**: Jaya Sri Vardhan Samgoju
- **Intern ID**: CITS3800
- **Email**: srivardhansamogju@gmail.com

---

## Project Structure

```
Customer-Churn-Analysis/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw dataset
│   └── processed/
│       ├── cleaned_churn_data.csv                # Cleaned dataset
│       ├── processed_train.csv                   # Scaled & encoded train data
│       └── processed_test.csv                    # Scaled & encoded test data
│
├── notebooks/
│   ├── EDA.ipynb                                 # Exploratory Data Analysis
│   └── Model_Training.ipynb                      # Model experimentation
│
├── src/
│   ├── data_ingestion.py                         # Downloads raw dataset
│   ├── preprocessing.py                          # Data cleaning & type conversion
│   ├── feature_engineering.py                    # Bins numeric & maps categorical
│   ├── train_model.py                            # Model comparisons
│   ├── evaluate_model.py                         # Evaluation plots & report gen
│   └── predict.py                                # Inference pipeline helper
│
├── artifacts/
│   ├── model.pkl                                 # Trained XGBoost model
│   ├── scaler.pkl                                # Standard Scaler instance
│   ├── encoder.pkl                               # One-Hot Encoder instance
│   ├── model_comparison.csv                      # Metrics of all models
│   ├── business_interpretation_report.md         # Narrative model summary
│   ├── confusion_matrix.png                      # CM visual asset
│   ├── roc_curve.png                             # ROC curve asset
│   ├── feature_importance.png                    # Importances chart
│   └── prediction_distribution.png               # Probabilities histogram
│
├── streamlit_app.py                              # Streamlit Dashboard UI
├── requirements.txt                              # Required packages
└── README.md                                     # Documentation
```

---

## Dataset Information

The project utilizes the **IBM Telco Customer Churn Dataset**.
- **Target Variable**: `Churn` (Yes/No - indicating if the customer left within the last month).
- **Features Used**:
  - *Demographics*: Gender, SeniorCitizen status, Partner status, Dependents.
  - *Services*: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies.
  - *Account & Billing*: Contract type, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, and tenure.

---

## Installation & Setup Instructions

To run this project perfectly on your local machine, follow these steps:

### 1. Clone or Open the Workspace Directory
Ensure you are operating in the project root directory:
```bash
cd "c:\Users\user\Documents\Laptop\credit card\Customer Churn Analysis"
```

### 2. Set Up a Virtual Environment (Recommended)
Create and activate a Python virtual environment to keep dependencies isolated:
```bash
# Create environment
python -m venv venv

# Activate environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
Install all required libraries using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## How to Run the End-to-End Pipeline

We have structured the codebase sequentially. Run the following scripts in order to execute the pipeline from ingestion to training:

### Step 1: Ingest Data
Downloads the raw dataset from a public raw GitHub URL:
```bash
python src/data_ingestion.py
```

### Step 2: Preprocess Data
Performs cleaning, removes identifier columns, converts types, and outputs a clean file:
```bash
python src/preprocessing.py
```

### Step 3: Feature Engineering
Generates engineered features, fits and saves transformers, and outputs train/test splits:
```bash
python src/feature_engineering.py
```

### Step 4: Model Training & Comparison
Trains and evaluates 5 machine learning models, outputs a comparison metrics table, and saves the best model:
```bash
python src/train_model.py
```

### Step 5: Model Evaluation & Visual Assets Generation
Generates evaluation plots and the Business Interpretation Report:
```bash
python src/evaluate_model.py
```

### Step 6: Start the Streamlit Web App
Launch the interactive web portal:
```bash
streamlit run streamlit_app.py
```
This command will launch a local server and automatically open the application in your default web browser (typically at `http://localhost:8501`).

---

## Model Performance Summary

We compared five classifiers on the holdout test set (20% split). The best model was selected based on the **F1 Score** and **ROC-AUC**:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost (Best)** | **80.34%** | **65.90%** | **53.74%** | **59.20%** | **84.31%** |
| Logistic Regression | 80.62% | 67.24% | 52.67% | 59.07% | 84.62% |
| Gradient Boosting | 80.13% | 66.21% | 51.34% | 57.83% | 84.26% |
| Random Forest | 79.99% | 65.97% | 50.80% | 57.40% | 84.24% |
| Decision Tree | 78.50% | 61.95% | 49.20% | 54.84% | 82.36% |

*Note: The best classifier has been saved to `artifacts/model.pkl`.*

---

## Key Features of the Streamlit Application

1. **🔮 Churn Predictor Tab**: 
   - Interactive input dashboard with widgets for demographic, service, and contract options.
   - Smart Auto-calculation of `Total Charges` based on Monthly charges and Tenure length.
   - High-end circular probability gauge meter.
   - Dynamic **Low / Medium / High Risk** warnings.
   - Actionable retention playbooks customized for each customer's specific threat tier.
2. **📈 Customer Insights Tab**:
   - Interactive, beautiful Plotly visualization charts comparing historical variables.
   - Distribution graphs showing how Monthly Charges, Tenure, and Contract types correlate with customer churn.
3. **🔬 Model Evaluation Metrics Tab**:
   - Displays real-time generated confusion matrices, ROC-AUC curves, prediction probability spreads, and top feature importances.
   - Renders a copy of the comprehensive Business Interpretation Report.

---

## Key Business Insights & Drivers

1. **Contract type** is the strongest predictor of churn. Customers on Month-to-month terms have a **42.7%** churn rate, whereas Two-Year terms drop to **2.8%**.
2. **Tenure** has an inverse relationship with churn. The first 12 months present the highest churn threat.
3. **Electronic Check** payment method leads to the highest churn (45.3%).
4. Customers lacking sticky services like **Tech Support** and **Online Security** are significantly more likely to leave.

---

## Future Improvements

- **Imbalance Handling**: Apply SMOTE (Synthetic Minority Over-sampling Technique) to see if we can raise the Recall metric.
- **Hyperparameter Tuning**: Perform a comprehensive GridSearch/RandomSearch on XGBoost parameters to squeeze out higher performance.
- **Explainability**: Integrate SHAP (SHapley Additive exPlanations) values to provide local feature attribution for predictions in the UI.
