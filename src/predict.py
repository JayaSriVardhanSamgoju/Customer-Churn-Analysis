import os
import pickle
import pandas as pd
import numpy as np

class ChurnPredictor:
    def __init__(self, model_dir: str = "artifacts"):
        """Loads all model artifacts required for predicting churn."""
        self.model_path = os.path.join(model_dir, "model.pkl")
        self.scaler_path = os.path.join(model_dir, "scaler.pkl")
        self.encoder_path = os.path.join(model_dir, "encoder.pkl")
        
        # Verify files exist
        for path in [self.model_path, self.scaler_path, self.encoder_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model artifact not found at {path}. Make sure models are trained.")
                
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(self.scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        with open(self.encoder_path, 'rb') as f:
            self.encoder = pickle.load(f)
            
        # Define schemas
        self.numerical_cols = [
            'tenure', 'MonthlyCharges', 'TotalCharges', 
            'Service Count', 'Average Spending Indicator', 'Customer Loyalty Score'
        ]
        
        self.categorical_cols = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
            'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
            'Contract', 'PaperlessBilling', 'PaymentMethod', 'Tenure Group', 'Charge Category'
        ]

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies feature engineering logic matching the training pipeline."""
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
                
        if 'InternetService' in df_engineered.columns:
            services_sum += df_engineered['InternetService'].isin(['DSL', 'Fiber optic']).astype(int)
            
        df_engineered['Service Count'] = services_sum
        
        # 4. Average Spending Indicator
        df_engineered['Average Spending Indicator'] = df_engineered['TotalCharges'] / (df_engineered['tenure'] + 1)
        
        # 5. Customer Loyalty Score
        contract_weights = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
        contract_weight_series = df_engineered['Contract'].map(contract_weights).fillna(1)
        df_engineered['Customer Loyalty Score'] = df_engineered['tenure'] * contract_weight_series * (df_engineered['Service Count'] + 1)
        
        return df_engineered

    def predict_churn(self, customer_data: dict) -> dict:
        """Takes raw customer data, processes it, and predicts churn probability and risk tier."""
        # Convert single dictionary to DataFrame
        df_raw = pd.DataFrame([customer_data])
        
        # Handle SeniorCitizen typing (convert to 0 or 1 if it is passed as yes/no, or preserve numeric)
        if 'SeniorCitizen' in df_raw.columns:
            if df_raw['SeniorCitizen'].iloc[0] in ['Yes', '1', 1]:
                df_raw['SeniorCitizen'] = 1
            else:
                df_raw['SeniorCitizen'] = 0
                
        # Engineer features
        df_engineered = self._engineer_features(df_raw)
        
        # Scale numerical fields
        scaled_num = self.scaler.transform(df_engineered[self.numerical_cols])
        scaled_num_df = pd.DataFrame(scaled_num, columns=self.numerical_cols)
        
        # Encode categorical fields
        encoded_cat = self.encoder.transform(df_engineered[self.categorical_cols])
        cat_feature_names = self.encoder.get_feature_names_out(self.categorical_cols)
        encoded_cat_df = pd.DataFrame(encoded_cat, columns=cat_feature_names)
        
        # Combine processed features (must match exactly the training columns order)
        X_processed = pd.concat([scaled_num_df, encoded_cat_df], axis=1)
        
        # Calculate probabilities
        prob = self.model.predict_proba(X_processed)[0, 1]
        prediction = int(self.model.predict(X_processed)[0])
        
        # Assign risk tier
        if prob >= 0.70:
            risk_category = "High Risk"
        elif prob >= 0.30:
            risk_category = "Medium Risk"
        else:
            risk_category = "Low Risk"
            
        return {
            "prediction": "Likely to Churn" if prediction == 1 else "Not Likely to Churn",
            "probability": float(prob),
            "risk_category": risk_category
        }

if __name__ == "__main__":
    # Test dictionary simulating a raw customer input
    mock_customer = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 2,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.25,
        'TotalCharges': 170.50
    }
    
    predictor = ChurnPredictor()
    result = predictor.predict_churn(mock_customer)
    print("\nMock Customer Input details:")
    for k, v in mock_customer.items():
        print(f"  {k}: {v}")
        
    print("\nPrediction Output Results:")
    print(f"  Prediction: {result['prediction']}")
    print(f"  Churn Probability Score: {result['probability']:.4f} ({result['probability']*100:.1f}%)")
    print(f"  Risk Category: {result['risk_category']}")
