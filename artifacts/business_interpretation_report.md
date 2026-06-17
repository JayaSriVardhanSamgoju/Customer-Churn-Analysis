# Business Interpretation & Model Evaluation Report

## Model Selection & Evaluation Summary
The best performing model on the test dataset was **XGBoost**.

### Model Performance Metrics (Test Set):
- **Accuracy**: 0.8034 (Ability to classify all records correctly)
- **ROC-AUC Score**: 0.8431 (Degree of class separation ability)
- **F1 Score**: 0.5920 (Balanced metric between Precision and Recall)
- **Precision**: 0.6590 (When predicting Churn, how often is it correct)
- **Recall**: 0.5374 (Out of all actual churned customers, how many did we capture)

### Classification Report:
```text
              precision    recall  f1-score   support

           0       0.84      0.90      0.87      1035
           1       0.66      0.54      0.59       374

    accuracy                           0.80      1409
   macro avg       0.75      0.72      0.73      1409
weighted avg       0.79      0.80      0.80      1409

```

---

## Key Drivers of Customer Churn
Based on feature importances, the following five attributes are the most critical factors influencing whether a customer will churn:

- **Contract_Month-to-month** (Importance: 0.5167)
- **InternetService_Fiber optic** (Importance: 0.1348)
- **OnlineSecurity_No** (Importance: 0.0343)
- **InternetService_DSL** (Importance: 0.0299)
- **Contract_Two year** (Importance: 0.0218)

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
