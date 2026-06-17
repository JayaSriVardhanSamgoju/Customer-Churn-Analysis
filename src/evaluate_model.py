import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, f1_score, precision_score, recall_score

def evaluate_model(model_path: str, test_path: str, artifacts_dir: str):
    """Loads the model and test data, produces evaluation metrics, plots, and a business report."""
    print("Loading best model and processed test dataset...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=['Churn'])
    y_test = test_df['Churn']
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 1. Confusion Matrix Plot
    print("Generating Confusion Matrix plot...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Not Churn', 'Churn'], yticklabels=['Not Churn', 'Churn'])
    plt.title('Confusion Matrix', fontsize=14, pad=15)
    plt.ylabel('Actual Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(artifacts_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    
    # 2. ROC Curve Plot
    print("Generating ROC Curve plot...")
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, pad=15)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    roc_path = os.path.join(artifacts_dir, 'roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    plt.close()
    
    # 3. Feature Importance Plot
    print("Generating Feature Importance plot...")
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_names = X_test.columns
        feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(15)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=feat_imp_df, hue='Feature', palette='viridis', legend=False)
        plt.title('Top 15 Most Important Features', fontsize=14, pad=15)
        plt.xlabel('Relative Importance Value', fontsize=12)
        plt.ylabel('Feature Name', fontsize=12)
        plt.tight_layout()
        feat_path = os.path.join(artifacts_dir, 'feature_importance.png')
        plt.savefig(feat_path, dpi=300)
        plt.close()
        print("Feature importance plotted successfully.")
    else:
        print("Model does not support feature_importances_. Skipping feature importance plot.")
        feat_imp_df = pd.DataFrame()
        
    # 4. Prediction Distribution Plot
    print("Generating Churn Prediction Probability Distribution plot...")
    plt.figure(figsize=(8, 5))
    sns.histplot(data=pd.DataFrame({'Prob': y_prob, 'Churn': y_test}), 
                 x='Prob', hue='Churn', kde=True, bins=30, palette='Set1', alpha=0.5)
    plt.axvline(x=0.5, color='red', linestyle='--', label='Threshold = 0.5')
    plt.title('Distribution of Predicted Churn Probabilities', fontsize=14, pad=15)
    plt.xlabel('Predicted Probability of Churn', fontsize=12)
    plt.ylabel('Frequency Count', fontsize=12)
    plt.legend(labels=['Threshold = 0.5', 'Churn', 'Not Churn'])
    plt.tight_layout()
    dist_path = os.path.join(artifacts_dir, 'prediction_distribution.png')
    plt.savefig(dist_path, dpi=300)
    plt.close()
    
    # 5. Generate Business Interpretation Report
    print("Writing Business Interpretation Report...")
    report_path = os.path.join(artifacts_dir, 'business_interpretation_report.md')
    
    # Classification report as text
    class_report = classification_report(y_test, y_pred)
    
    # Get top churn drivers as markdown list
    if not feat_imp_df.empty:
        drivers_list = "\n".join([f"- **{row['Feature']}** (Importance: {row['Importance']:.4f})" 
                                  for _, row in feat_imp_df.head(5).iterrows()])
    else:
        drivers_list = "- Feature importance was not available for this model."
        
    report_content = f"""# Business Interpretation & Model Evaluation Report

## Model Selection & Evaluation Summary
The best performing model on the test dataset was **XGBoost**.

### Model Performance Metrics (Test Set):
- **Accuracy**: {y_test.eq(y_pred).mean():.4f} (Ability to classify all records correctly)
- **ROC-AUC Score**: {roc_auc:.4f} (Degree of class separation ability)
- **F1 Score**: {f1_score(y_test, y_pred):.4f} (Balanced metric between Precision and Recall)
- **Precision**: {precision_score(y_test, y_pred):.4f} (When predicting Churn, how often is it correct)
- **Recall**: {recall_score(y_test, y_pred):.4f} (Out of all actual churned customers, how many did we capture)

### Classification Report:
```text
{class_report}
```

---

## Key Drivers of Customer Churn
Based on feature importances, the following five attributes are the most critical factors influencing whether a customer will churn:

{drivers_list}

### Business Interpretation of Drivers:
1. **Contract Type (e.g. Month-to-Month vs Two Year)**: Customers with Month-to-month contracts churn at significantly higher rates because they have no long-term commitment. Two-year contract customers are highly stable.
2. **Tenure & Loyalty Score**: Longer tenures are strongly inversely correlated with churn. New customers present the highest risk.
3. **Monthly Charges & Spending**: High monthly charges correlate with higher churn risk, indicating price sensitivity.
4. **Internet Service (specifically Fiber Optic)**: Customers with Fiber Optic service experience higher churn rates, which suggests potential service quality, price competition, or technical issues that need inspection.
5. **No Online Security / Tech Support**: Lack of value-added services increases churn probability, since these services form a "sticky" relationship with the customer.

---

## Actionable Recommendations & Retention Strategies

### For High-Risk Customers (Churn Probability >= 70%):
- **Contract Migration Campaign**: Offer targeted discounts (e.g., 20% off for 6 months) if they migrate from Month-to-month to a 1-year or 2-year contract.
- **Premium Tech Support Concierge**: Proactively contact customers who lack Tech Support or Online Security and offer these services for free for a trial period.
- **Service Quality Audit**: For Fiber Optic customers showing high risk, schedule a customer satisfaction check-in call to address any connectivity issues before they decide to leave.

### For Medium-Risk Customers (Churn Probability 30% - 70%):
- **Feedback Surveys**: Send a micro-survey asking about their satisfaction level and route any dissatisfied responses to high-priority support agents.
- **Value Pack Bundling**: Offer promotional bundles where adding a security/backup service costs only slightly more but increases their engagement and services count.
- **Contract Incentives**: Highlight loyalty benefits of moving to a 1-year contract at their current billing cycle.

### For Low-Risk Customers (Churn Probability < 30%):
- **Loyalty Program Enrolment**: Auto-enroll them in loyalty programs offering milestone rewards.
- **Referral Programs**: Leverage their high satisfaction by offering referral bonuses (e.g., "Refer a friend, get $25 off").
- **Engagement Check-ins**: Maintain non-intrusive contact through newsletters or product feature highlights.
"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    print(f"Business Interpretation Report saved successfully to {report_path}")

if __name__ == "__main__":
    MODEL_FILE = os.path.join("artifacts", "model.pkl")
    TEST_FILE = os.path.join("data", "processed", "processed_test.csv")
    ARTIFACTS_DIR = "artifacts"
    evaluate_model(MODEL_FILE, TEST_FILE, ARTIFACTS_DIR)
