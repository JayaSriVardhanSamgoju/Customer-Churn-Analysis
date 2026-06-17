import os
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def train_and_evaluate(train_path: str, test_path: str, artifacts_dir: str):
    """Trains multiple classifiers, compares performance, and saves the best model."""
    print("Loading processed training and testing datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Split features and target
    X_train = train_df.drop(columns=['Churn'])
    y_train = train_df['Churn']
    X_test = test_df.drop(columns=['Churn'])
    y_test = test_df['Churn']
    
    print(f"Features dimension: {X_train.shape[1]}")
    
    # Define models to train
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, 
                                 eval_metric='logloss', random_state=42)
    }
    
    results = []
    trained_models = {}
    
    print("\nTraining and evaluating models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": roc_auc
        })
        
    results_df = pd.DataFrame(results)
    print("\nModel Comparison Table:")
    print(results_df.to_string(index=False))
    
    # Save comparison to processed folder for documentation
    os.makedirs(artifacts_dir, exist_ok=True)
    comparison_path = os.path.join(artifacts_dir, "model_comparison.csv")
    results_df.to_csv(comparison_path, index=False)
    print(f"\nSaved model comparison details to {comparison_path}")
    
    # Choose the best model based on F1 Score (or ROC-AUC)
    # Using F1 Score is standard for imbalanced classes (Churn)
    best_row = results_df.loc[results_df['F1 Score'].idxmax()]
    best_model_name = best_row['Model']
    print(f"\nBest Model selected: {best_model_name} (F1 Score: {best_row['F1 Score']:.4f}, ROC-AUC: {best_row['ROC-AUC']:.4f})")
    
    # Save best model
    best_model = trained_models[best_model_name]
    model_save_path = os.path.join(artifacts_dir, "model.pkl")
    with open(model_save_path, 'wb') as f:
        pickle.dump(best_model, f)
        
    print(f"Successfully saved the best model ({best_model_name}) to: {model_save_path}")

if __name__ == "__main__":
    TRAIN_FILE = os.path.join("data", "processed", "processed_train.csv")
    TEST_FILE = os.path.join("data", "processed", "processed_test.csv")
    ARTIFACTS_DIR = "artifacts"
    train_and_evaluate(TRAIN_FILE, TEST_FILE, ARTIFACTS_DIR)
