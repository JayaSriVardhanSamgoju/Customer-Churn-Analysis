import os
import pandas as pd
import numpy as np

def preprocess_data(input_path: str, output_path: str):
    """Cleans raw churn data and saves it to output_path."""
    print(f"Starting data preprocessing from {input_path}...")
    
    # Load dataset
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input raw dataset file not found at: {input_path}")
        
    df = pd.read_csv(input_path)
    print(f"Initial row count: {len(df)}")
    
    # Remove duplicates
    duplicates_count = df.duplicated().sum()
    if duplicates_count > 0:
        print(f"Removing {duplicates_count} duplicate rows...")
        df = df.drop_duplicates()
        
    # Clean TotalCharges column
    # TotalCharges contains empty spaces for clients with tenure = 0
    # Strip whitespace and check empty strings
    df['TotalCharges'] = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
    
    # Convert to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # For rows where TotalCharges is missing, it is because tenure is 0.
    # We will fill TotalCharges with 0.0 since they have just signed up and not completed a billing cycle.
    missing_total_charges = df['TotalCharges'].isna().sum()
    print(f"Found {missing_total_charges} rows with missing TotalCharges (tenure == 0). Filling with 0.0.")
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
    
    # Validate other missing values
    missing_val_summary = df.isnull().sum()
    if missing_val_summary.sum() > 0:
        print("Warning: Other columns have missing values:")
        print(missing_val_summary[missing_val_summary > 0])
    else:
        print("No other missing values found.")
        
    # Convert SeniorCitizen to categorical mapping/string if needed, 
    # but the feature list says SeniorCitizen is an input feature. It is numeric 0/1. Let's keep it numeric 0/1.
    
    # Encode target variable: Churn (Yes -> 1, No -> 0)
    if 'Churn' in df.columns:
        print("Encoding target variable 'Churn'...")
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    else:
        raise ValueError("Target column 'Churn' not found in dataset!")
        
    # Drop customerID since it is a unique identifier
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        print("Dropped 'customerID' column.")
        
    # Double check types
    print("\nProcessed Data Schema:")
    print(df.dtypes)
    
    # Save cleaned data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Successfully saved cleaned dataset to: {output_path} (Shape: {df.shape})")

if __name__ == "__main__":
    INPUT_FILE = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    OUTPUT_FILE = os.path.join("data", "processed", "cleaned_churn_data.csv")
    preprocess_data(INPUT_FILE, OUTPUT_FILE)
