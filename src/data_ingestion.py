import os
import requests
import pandas as pd

def ingest_data(url: str, output_path: str):
    """Downloads dataset from URL and saves it to output_path."""
    print(f"Starting data ingestion from {url}...")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    try:
        # Fetch the content of the file
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        # Write to file
        with open(output_path, 'wb') as f:
            f.write(response.content)
            
        print(f"Successfully downloaded raw dataset to: {output_path}")
        
        # Check shape of downloaded dataset to validate
        df = pd.read_csv(output_path)
        print(f"Dataset Shape: {df.shape}")
        print("Columns in Dataset:")
        print(list(df.columns))
        
    except Exception as e:
        print(f"Error occurred during data ingestion: {str(e)}")
        raise e

if __name__ == "__main__":
    DATASET_URL = "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    OUTPUT_FILE = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    ingest_data(DATASET_URL, OUTPUT_FILE)
