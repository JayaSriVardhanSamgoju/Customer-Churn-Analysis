import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates all engineered features for Churn prediction."""
    df_engineered = df.copy()
    
    # 1. Tenure Group
    bins_tenure = [-1, 12, 24, 48, 60, 1000]
    labels_tenure = ['0-12 Months', '12-24 Months', '24-48 Months', '48-60 Months', '>60 Months']
    df_engineered['Tenure Group'] = pd.cut(df_engineered['tenure'], bins=bins_tenure, labels=labels_tenure)
    df_engineered['Tenure Group'] = df_engineered['Tenure Group'].astype(str)
    
    # 2. Charge Category
    bins_charges = [0, 35, 70, 1000]
    labels_charges = ['Low', 'Medium', 'High']
    df_engineered['Charge Category'] = pd.cut(df_engineered['MonthlyCharges'], bins=bins_charges, labels=labels_charges)
    df_engineered['Charge Category'] = df_engineered['Charge Category'].astype(str)
    
    # 3. Service Count
    # List of service columns to evaluate
    service_cols = {
        'PhoneService': lambda x: x == 'Yes',
        'MultipleLines': lambda x: x == 'Yes',
        'OnlineSecurity': lambda x: x == 'Yes',
        'OnlineBackup': lambda x: x == 'Yes',
        'DeviceProtection': lambda x: x == 'Yes',
        'TechSupport': lambda x: x == 'Yes',
        'StreamingTV': lambda x: x == 'Yes',
        'StreamingMovies': lambda x: x == 'Yes'
    }
    
    services_sum = pd.Series(0, index=df_engineered.index)
    for col, check_func in service_cols.items():
        if col in df_engineered.columns:
            services_sum += df_engineered[col].apply(check_func).astype(int)
            
    # Include InternetService as a service if it's DSL or Fiber optic
    if 'InternetService' in df_engineered.columns:
        services_sum += df_engineered['InternetService'].isin(['DSL', 'Fiber optic']).astype(int)
        
    df_engineered['Service Count'] = services_sum
    
    # 4. Average Spending Indicator (TotalCharges / tenure, handling division by 0)
    df_engineered['Average Spending Indicator'] = df_engineered['TotalCharges'] / (df_engineered['tenure'] + 1)
    
    # 5. Customer Loyalty Score
    # Map Contract type to numeric weights: Month-to-month -> 1, One year -> 2, Two year -> 3
    contract_weights = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
    contract_weight_series = df_engineered['Contract'].map(contract_weights).fillna(1)
    df_engineered['Customer Loyalty Score'] = df_engineered['tenure'] * contract_weight_series * (df_engineered['Service Count'] + 1)
    
    return df_engineered

def process_features(input_path: str, output_dir: str, artifacts_dir: str):
    """Loads cleaned data, performs feature engineering, scaling, encoding, and saves outputs."""
    print(f"Loading cleaned dataset from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Run feature engineering
    df_engineered = create_engineered_features(df)
    print("Engineered features created.")
    
    # Define feature lists
    numerical_cols = [
        'tenure', 'MonthlyCharges', 'TotalCharges', 
        'Service Count', 'Average Spending Indicator', 'Customer Loyalty Score'
    ]
    
    categorical_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
        'Contract', 'PaperlessBilling', 'PaymentMethod', 'Tenure Group', 'Charge Category'
    ]
    
    # Split features and target
    X = df_engineered.drop(columns=['Churn'])
    y = df_engineered['Churn']
    
    # Perform Train-Test Split (stratify to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Initialize and fit StandardScaler on train numerical columns
    print("Fitting StandardScaler...")
    scaler = StandardScaler()
    scaler.fit(X_train[numerical_cols])
    
    # Initialize and fit OneHotEncoder on train categorical columns
    print("Fitting OneHotEncoder...")
    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
    encoder.fit(X_train[categorical_cols])
    
    # Save the fitted scaler and encoder
    os.makedirs(artifacts_dir, exist_ok=True)
    scaler_path = os.path.join(artifacts_dir, "scaler.pkl")
    encoder_path = os.path.join(artifacts_dir, "encoder.pkl")
    
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    with open(encoder_path, 'wb') as f:
        pickle.dump(encoder, f)
    print(f"Saved scaler to {scaler_path} and encoder to {encoder_path}")
    
    # Transform train data
    scaled_num_train = scaler.transform(X_train[numerical_cols])
    encoded_cat_train = encoder.transform(X_train[categorical_cols])
    cat_feature_names = encoder.get_feature_names_out(categorical_cols)
    
    scaled_num_train_df = pd.DataFrame(scaled_num_train, columns=numerical_cols, index=X_train.index)
    encoded_cat_train_df = pd.DataFrame(encoded_cat_train, columns=cat_feature_names, index=X_train.index)
    
    train_processed = pd.concat([scaled_num_train_df, encoded_cat_train_df, y_train], axis=1)
    
    # Transform test data
    scaled_num_test = scaler.transform(X_test[numerical_cols])
    encoded_cat_test = encoder.transform(X_test[categorical_cols])
    
    scaled_num_test_df = pd.DataFrame(scaled_num_test, columns=numerical_cols, index=X_test.index)
    encoded_cat_test_df = pd.DataFrame(encoded_cat_test, columns=cat_feature_names, index=X_test.index)
    
    test_processed = pd.concat([scaled_num_test_df, encoded_cat_test_df, y_test], axis=1)
    
    # Save processed train/test datasets
    os.makedirs(output_dir, exist_ok=True)
    train_processed_path = os.path.join(output_dir, "processed_train.csv")
    test_processed_path = os.path.join(output_dir, "processed_test.csv")
    
    train_processed.to_csv(train_processed_path, index=False)
    test_processed.to_csv(test_processed_path, index=False)
    
    print(f"Saved processed train data (shape {train_processed.shape}) to {train_processed_path}")
    print(f"Saved processed test data (shape {test_processed.shape}) to {test_processed_path}")

if __name__ == "__main__":
    INPUT_FILE = os.path.join("data", "processed", "cleaned_churn_data.csv")
    OUTPUT_DIR = os.path.join("data", "processed")
    ARTIFACTS_DIR = "artifacts"
    process_features(INPUT_FILE, OUTPUT_DIR, ARTIFACTS_DIR)
