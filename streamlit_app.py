import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.predict import ChurnPredictor

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stAlert {
        border-radius: 8px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid #e9ecef;
        margin-bottom: 20px;
    }
    .risk-low {
        color: #2ecc71;
        font-weight: bold;
    }
    .risk-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .risk-high {
        color: #e74c3c;
        font-weight: bold;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# Title & Header
st.title("📊 Customer Churn Prediction System")
st.markdown("An end-to-end Machine Learning pipeline utilizing customer demographics, product options, subscription history, and billing metrics to identify churn risks and recommend retention strategies.")
st.markdown("---")

# Load predictor
@st.cache_resource
def get_predictor():
    try:
        return ChurnPredictor()
    except Exception as e:
        st.error(f"Error loading model components: {str(e)}. Make sure you run data ingestion and model training first.")
        return None

predictor = get_predictor()

# Load cleaned data for visualizations
@st.cache_data
def load_visualization_data():
    path = os.path.join("data", "processed", "cleaned_churn_data.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

df_viz = load_visualization_data()

# ----------------- SIDEBAR INPUTS -----------------
st.sidebar.header("👤 Customer Profile Input")

st.sidebar.subheader("Demographics")
gender = st.sidebar.selectbox("Gender", ["Male", "Female"], index=0)
senior_citizen = st.sidebar.selectbox("Senior Citizen (Age >= 65)", ["No", "Yes"], index=0)
partner = st.sidebar.selectbox("Has Partner?", ["No", "Yes"], index=0)
dependents = st.sidebar.selectbox("Has Dependents?", ["No", "Yes"], index=0)

st.sidebar.subheader("Services Subscribed")
phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"], index=0)
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], index=0)
internet_service = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=0)
online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"], index=0)
online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"], index=0)
device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"], index=0)
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=0)
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"], index=0)
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], index=0)

st.sidebar.subheader("Billing & Contract Details")
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], index=0)
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"], index=0)
payment_method = st.sidebar.selectbox("Payment Method", [
    "Electronic check", 
    "Mailed check", 
    "Bank transfer (automatic)", 
    "Credit card (automatic)"
], index=0)

tenure = st.sidebar.slider("Tenure (Months with company)", min_value=0, max_value=72, value=12, step=1)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.25)

# Smart automatic Total Charges computation
auto_total = st.sidebar.checkbox("Auto-calculate Total Charges", value=True)
if auto_total:
    total_charges = float(tenure * monthly_charges)
    st.sidebar.info(f"Auto-calculated Total Charges: ${total_charges:,.2f}")
else:
    total_charges = st.sidebar.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=float(tenure * monthly_charges), step=5.0)

# Build customer dictionary
customer_dict = {
    'gender': gender,
    'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges
}

# ----------------- MAIN LAYOUT -----------------

tab1, tab2, tab3 = st.tabs(["🔮 Churn Predictor", "📈 Customer Insights", "🔬 Model Evaluation Metrics"])

# Tab 1: Live Predictor
with tab1:
    st.header("🔮 Customer Churn Risk Calculator")
    st.markdown("Adjust parameters in the sidebar panel and click **Predict Churn** to analyze risk probabilities.")
    
    col_input, col_result = st.columns([1, 1])
    
    with col_input:
        st.subheader("Selected Profile Summary")
        
        # Display inputs in small metrics cards
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Contract:** `{contract}`")
            st.markdown(f"**Internet Service:** `{internet_service}`")
            st.markdown(f"**Payment:** `{payment_method}`")
        with c2:
            st.markdown(f"**Tenure:** `{tenure} months`")
            st.markdown(f"**Monthly Billing:** `${monthly_charges:.2f}`")
            st.markdown(f"**Total Billing:** `${total_charges:.2f}`")
            
        predict_btn = st.button("Predict Churn Risk", type="primary", use_container_width=True)
        
    with col_result:
        if predict_btn:
            if predictor is None:
                st.error("Predictor engine not loaded. Check logs.")
            else:
                with st.spinner("Analyzing profile features..."):
                    result = predictor.predict_churn(customer_dict)
                    
                prob = result['probability']
                pred_label = result['prediction']
                risk = result['risk_category']
                
                # Visual Indicator
                st.subheader("Analysis Output")
                
                # Gauge representation
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability (%)", 'font': {'size': 18}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "#2c3e50"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': '#2ecc71'},
                            {'range': [30, 70], 'color': '#f39c12'},
                            {'range': [70, 100], 'color': '#e74c3c'}
                        ]
                    }
                ))
                fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)
                
                # Display output alerts
                if risk == "High Risk":
                    st.error(f"⚠️ **Result:** {pred_label} — **{risk}** (Probability: {prob*100:.1f}%)")
                elif risk == "Medium Risk":
                    st.warning(f"🔔 **Result:** {pred_label} — **{risk}** (Probability: {prob*100:.1f}%)")
                else:
                    st.success(f"✅ **Result:** {pred_label} — **{risk}** (Probability: {prob*100:.1f}%)")
        else:
            st.info("👈 Set customer details in the sidebar panel and click 'Predict Churn Risk' to see results.")
            
    # Business Recommendation Section
    st.markdown("---")
    st.subheader("💡 Strategic Retention Recommendations")
    
    if predict_btn and predictor is not None:
        result = predictor.predict_churn(customer_dict)
        risk = result['risk_category']
        prob_pct = result['probability'] * 100
        
        if risk == "High Risk":
            st.markdown(f"""
            <div style="background-color: #fdf2f2; padding: 20px; border-radius: 8px; border-left: 6px solid #e74c3c;">
                <h4 style="color: #c53030; margin-top:0;">Retention Playbook: High Churn Threat ({prob_pct:.1f}%)</h4>
                <ul>
                    <li><b>Contract Migration Campaign</b>: Offer a targeted discount of 20% on a 1-Year or 2-Year contract. Upgrading Month-to-Month contracts is our highest leverage action.</li>
                    <li><b>Dedicated Account Manager Check-In</b>: Schedule a direct callback within 24 hours to address service issues.</li>
                    <li><b>Complementary Value Add-ons</b>: Offer Tech Support or Online Security free for 3 months to build sticky usage.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        elif risk == "Medium Risk":
            st.markdown(f"""
            <div style="background-color: #fffaf0; padding: 20px; border-radius: 8px; border-left: 6px solid #f39c12;">
                <h4 style="color: #dd6b20; margin-top:0;">Nurture Playbook: Moderate Churn Risk ({prob_pct:.1f}%)</h4>
                <ul>
                    <li><b>Engagement Surveys</b>: Send a micro-feedback questionnaire to check satisfaction levels.</li>
                    <li><b>Smart Bundling</b>: Propose secondary services (e.g. Online Backup, Device Protection) at a 50% discount to deepen account depth.</li>
                    <li><b>Loyalty Points Promotion</b>: Award loyalty credits redeemable on their next billing cycle.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background-color: #f0fdf4; padding: 20px; border-radius: 8px; border-left: 6px solid #2ecc71;">
                <h4 style="color: #15803d; margin-top:0;">Growth Playbook: Healthy Customer Accounts ({prob_pct:.1f}%)</h4>
                <ul>
                    <li><b>Advocacy & Referral</b>: Target this customer for referral programs (e.g. "Refer a friend, get $25 off").</li>
                    <li><b>Automatic Loyalty Benefits</b>: Ensure the customer is aware of long-tenure rewards.</li>
                    <li><b>Upsell Opportunities</b>: Gently highlight upgrades (e.g., speed bumps or premium entertainment options) during billing cycles.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.write("No predictions run yet. Business recommendations will appear once a prediction is calculated.")

# Tab 2: Customer Insights Dashboard
with tab2:
    st.header("📈 Historical Churn Analytics Dashboard")
    st.markdown("Visualize trends and characteristics of customers in the historical database to understand factors driving churn.")
    
    if df_viz is None:
        st.warning("Cleaned visualization dataset not found in data/processed/. Run preprocessing first.")
    else:
        # Create layouts
        c1, c2 = st.columns(2)
        
        # 1. Churn Ratio (Donut Chart)
        with c1:
            st.subheader("Overall Churn Distribution")
            churn_counts = df_viz['Churn'].map({1: 'Churned', 0: 'Active'}).value_counts()
            fig = px.pie(
                names=churn_counts.index, 
                values=churn_counts.values,
                hole=0.4,
                color_discrete_sequence=['#2ecc71', '#e74c3c']
            )
            fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300)
            st.plotly_chart(fig, use_container_width=True)
            
        # 2. Contract Type analysis
        with c2:
            st.subheader("Churn Rate by Contract Type")
            # Calculate percentages
            contract_churn = df_viz.groupby('Contract')['Churn'].mean().reset_index()
            contract_churn['Churn Rate (%)'] = contract_churn['Churn'] * 100
            fig = px.bar(
                contract_churn, 
                x='Contract', 
                y='Churn Rate (%)',
                color='Contract',
                text='Churn Rate (%)',
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig.update_layout(showlegend=False, height=300, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            
        # Row 2
        c3, c4 = st.columns(2)
        
        # 3. Monthly Charges
        with c3:
            st.subheader("Monthly Charges Density by Churn")
            df_viz_mapped = df_viz.copy()
            df_viz_mapped['Churn'] = df_viz_mapped['Churn'].map({1: 'Churned', 0: 'Active'})
            fig = px.box(
                df_viz_mapped, 
                x='Churn', 
                y='MonthlyCharges', 
                color='Churn',
                color_discrete_sequence=['#2ecc71', '#e74c3c']
            )
            fig.update_layout(showlegend=False, height=350, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            
        # 4. Tenure Analysis
        with c4:
            st.subheader("Tenure Boxplot by Churn")
            fig = px.box(
                df_viz_mapped, 
                x='Churn', 
                y='tenure', 
                color='Churn',
                color_discrete_sequence=['#2ecc71', '#e74c3c']
            )
            fig.update_layout(showlegend=False, height=350, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

# Tab 3: Model Evaluation Details
with tab3:
    st.header("🔬 Model Performance & Performance Assets")
    st.markdown("These evaluation metrics and plots demonstrate the validation performance of the underlying machine learning pipeline.")
    
    # We display the generated assets from the artifacts folder
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("Confusion Matrix")
        if os.path.exists("artifacts/confusion_matrix.png"):
            st.image("artifacts/confusion_matrix.png", use_container_width=True)
        else:
            st.info("Confusion Matrix chart not generated yet. Run evaluate_model.py.")
            
        st.subheader("Feature Importance Plot")
        if os.path.exists("artifacts/feature_importance.png"):
            st.image("artifacts/feature_importance.png", use_container_width=True)
        else:
            st.info("Feature Importance chart not generated yet. Run evaluate_model.py.")
            
    with c2:
        st.subheader("Receiver Operating Characteristic (ROC) Curve")
        if os.path.exists("artifacts/roc_curve.png"):
            st.image("artifacts/roc_curve.png", use_container_width=True)
        else:
            st.info("ROC Curve chart not generated yet. Run evaluate_model.py.")
            
        st.subheader("Prediction Distribution (Probability)")
        if os.path.exists("artifacts/prediction_distribution.png"):
            st.image("artifacts/prediction_distribution.png", use_container_width=True)
        else:
            st.info("Prediction distribution chart not generated yet. Run evaluate_model.py.")
            
    # Business interpretation report render
    st.markdown("---")
    st.subheader("Detailed Model Evaluation Report")
    
    report_path = "artifacts/business_interpretation_report.md"
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            st.markdown(f.read())
    else:
        st.info("Business Interpretation Report not generated yet. Run evaluate_model.py.")
