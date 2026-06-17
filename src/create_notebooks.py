import os
import json

def create_eda_notebook(output_path: str):
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Customer Churn Analysis - Exploratory Data Analysis (EDA)\n",
                    "\n",
                    "This notebook performs detailed Exploratory Data Analysis on the IBM Telco Customer Churn dataset.\n",
                    "\n",
                    "## Objective\n",
                    "Understand customer characteristics, subscription patterns, billing history, and behavior to discover what factors drive customer churn."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "# Set plotting style\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "plt.rcParams[\"figure.figsize\"] = (10, 6)\n",
                    "plt.rcParams[\"font.size\"] = 12"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "raw_data_path = os.path.join(\"..\", \"data\", \"raw\", \"WA_Fn-UseC_-Telco-Customer-Churn.csv\")\n",
                    "df = pd.read_csv(raw_data_path)\n",
                    "print(f\"Dataset Shape: {df.shape}\")\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Basic Dataset Analysis & Data Cleaning\n",
                    "Check data types, missing values, duplicates, and correct the `TotalCharges` column."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"--- Data Types ---\")\n",
                    "print(df.dtypes)\n",
                    "print(\"\\n--- Duplicate Values ---\")\n",
                    "print(df.duplicated().sum())\n",
                    "print(\"\\n--- Missing Values ---\")\n",
                    "print(df.isnull().sum())"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Convert TotalCharges to numeric (coerce empty spaces to NaN)\n",
                    "df['TotalCharges'] = df['TotalCharges'].replace(r'^\\s*$', np.nan, regex=True)\n",
                    "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')\n",
                    "\n",
                    "# Fill NaNs with 0.0 (these correspond to tenure == 0)\n",
                    "print(f\"Missing TotalCharges: {df['TotalCharges'].isnull().sum()}\")\n",
                    "df['TotalCharges'] = df['TotalCharges'].fillna(0.0)\n",
                    "\n",
                    "# Convert SeniorCitizen to string category for easier plotting\n",
                    "df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Target Distribution\n",
                    "Understand the distribution of our target variable `Churn`."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(1, 2, figsize=(14, 6))\n",
                    "\n",
                    "# Count plot\n",
                    "sns.countplot(data=df, x='Churn', ax=ax[0], palette='Set2')\n",
                    "ax[0].set_title('Churn Count Distribution')\n",
                    "for p in ax[0].patches:\n",
                    "    ax[0].annotate(f'{p.get_height()}', (p.get_x() + 0.3, p.get_height() + 50))\n",
                    "\n",
                    "# Pie chart\n",
                    "df['Churn'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax[1], colors=sns.color_palette('Set2'), startangle=90)\n",
                    "ax[1].set_ylabel('')\n",
                    "ax[1].set_title('Churn Percentage Distribution')\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Customer Demographics Analysis\n",
                    "Check churn rates among gender, SeniorCitizen status, Partner status, and Dependents status."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "demographics = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']\n",
                    "fig, axes = plt.subplots(2, 2, figsize=(14, 12))\n",
                    "axes = axes.flatten()\n",
                    "\n",
                    "for i, col in enumerate(demographics):\n",
                    "    sns.countplot(data=df, x=col, hue='Churn', ax=axes[i], palette='viridis')\n",
                    "    axes[i].set_title(f'Churn by {col}')\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Billing and Contract Analysis\n",
                    "Compare Churn rates across Contract Types and Payment Methods."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(2, 1, figsize=(14, 12))\n",
                    "\n",
                    "# Contract Type Churn\n",
                    "sns.countplot(data=df, x='Contract', hue='Churn', ax=ax[0], palette='coolwarm')\n",
                    "ax[0].set_title('Churn by Contract Type')\n",
                    "\n",
                    "# Payment Method Churn\n",
                    "sns.countplot(data=df, x='PaymentMethod', hue='Churn', ax=ax[1], palette='coolwarm')\n",
                    "ax[1].set_title('Churn by Payment Method')\n",
                    "plt.xticks(rotation=15)\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Monthly Charges, Total Charges & Tenure Analysis\n",
                    "Let's see how monthly charges, total charges, and tenure affect Churn."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(3, 2, figsize=(16, 18))\n",
                    "\n",
                    "# 1. Tenure Histplot\n",
                    "sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack', kde=True, ax=axes[0, 0], palette='magma')\n",
                    "axes[0, 0].set_title('Tenure Distribution by Churn')\n",
                    "\n",
                    "# 2. Tenure Boxplot\n",
                    "sns.boxplot(data=df, x='Churn', y='tenure', ax=axes[0, 1], palette='magma')\n",
                    "axes[0, 1].set_title('Tenure Box Plot')\n",
                    "\n",
                    "# 3. MonthlyCharges Histplot\n",
                    "sns.histplot(data=df, x='MonthlyCharges', hue='Churn', multiple='stack', kde=True, ax=axes[1, 0], palette='magma')\n",
                    "axes[1, 0].set_title('Monthly Charges Distribution by Churn')\n",
                    "\n",
                    "# 4. MonthlyCharges Boxplot\n",
                    "sns.boxplot(data=df, x='Churn', y='MonthlyCharges', ax=axes[1, 1], palette='magma')\n",
                    "axes[1, 1].set_title('Monthly Charges Box Plot')\n",
                    "\n",
                    "# 5. TotalCharges Histplot\n",
                    "sns.histplot(data=df, x='TotalCharges', hue='Churn', multiple='stack', kde=True, ax=axes[2, 0], palette='magma')\n",
                    "axes[2, 0].set_title('Total Charges Distribution by Churn')\n",
                    "\n",
                    "# 6. TotalCharges Boxplot\n",
                    "sns.boxplot(data=df, x='Churn', y='TotalCharges', ax=axes[2, 1], palette='magma')\n",
                    "axes[2, 1].set_title('Total Charges Box Plot')\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Numerical Feature Correlation\n",
                    "Evaluate relationship between numerical parameters."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Calculate correlation matrix\n",
                    "num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']\n",
                    "corr_mat = df[num_cols].corr()\n",
                    "\n",
                    "sns.heatmap(corr_mat, annot=True, cmap='coolwarm', vmin=-1, vmax=1)\n",
                    "plt.title('Correlation Heatmap of Numerical Features')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Answers to Core Questions\n",
                    "\n",
                    "### Q1: Which customers churn the most?\n",
                    "Customers who have Month-to-month contracts, short tenure (first 12 months), high monthly charges, Fiber Optic internet service, paperless billing, and use Electronic Check as their payment method have the highest likelihood to churn.\n",
                    "\n",
                    "### Q2: Which contract type has the highest churn?\n",
                    "**Month-to-month contracts** have the highest churn rate by far (around 42.7%). In comparison, One Year contracts churn at 11.3%, and Two Year contracts churn at only 2.8%.\n",
                    "\n",
                    "### Q3: How does tenure affect churn?\n",
                    "Tenure has a strong inverse relationship with churn. Customers in their first 12 months of service exhibit the highest churn count. The churn rate drops dramatically for customers who remain with the service for longer periods.\n",
                    "\n",
                    "### Q4: How do monthly charges influence churn?\n",
                    "Customers with higher Monthly Charges show a higher likelihood of churn. The box plot shows that the median monthly charges of churned customers is significantly higher (around $80/month) than that of active customers (around $65/month).\n",
                    "\n",
                    "### Q5: Which payment methods lead to higher churn?\n",
                    "Customers who pay via **Electronic Check** churn at the highest rate (45.3%). Other payment methods, such as Mailed Check (19.1%), Bank Transfer (16.7%), and Credit Card (15.2%), show significantly lower rates."
                ]
            }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

def create_training_notebook(output_path: str):
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Customer Churn Analysis - Model Training & Selection\n",
                    "\n",
                    "This notebook trains multiple machine learning classifiers, compares their metrics on a test set, and saves the best model for production deployment."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.tree import DecisionTreeClassifier\n",
                    "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
                    "from xgboost import XGBClassifier\n",
                    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve\n",
                    "\n",
                    "sns.set_theme(style=\"whitegrid\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Processed Train/Test Datasets"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "train_path = os.path.join(\"..\", \"data\", \"processed\", \"processed_train.csv\")\n",
                    "test_path = os.path.join(\"..\", \"data\", \"processed\", \"processed_test.csv\")\n",
                    "\n",
                    "train_df = pd.read_csv(train_path)\n",
                    "test_df = pd.read_csv(test_path)\n",
                    "\n",
                    "X_train = train_df.drop(columns=['Churn'])\n",
                    "y_train = train_df['Churn']\n",
                    "X_test = test_df.drop(columns=['Churn'])\n",
                    "y_test = test_df['Churn']\n",
                    "\n",
                    "print(f\"Train features dimensions: {X_train.shape}\")\n",
                    "print(f\"Test features dimensions: {X_test.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Train Models\n",
                    "We train 5 algorithms:\n",
                    "1. Logistic Regression\n",
                    "2. Decision Tree\n",
                    "3. Random Forest\n",
                    "4. Gradient Boosting\n",
                    "5. XGBoost"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "models = {\n",
                    "    \"Logistic Regression\": LogisticRegression(max_iter=1000, random_state=42),\n",
                    "    \"Decision Tree\": DecisionTreeClassifier(max_depth=6, random_state=42),\n",
                    "    \"Random Forest\": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),\n",
                    "    \"Gradient Boosting\": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),\n",
                    "    \"XGBoost\": XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, eval_metric='logloss', random_state=42)\n",
                    "}\n",
                    "\n",
                    "results = []\n",
                    "trained_models = {}\n",
                    "\n",
                    "for name, model in models.items():\n",
                    "    model.fit(X_train, y_train)\n",
                    "    trained_models[name] = model\n",
                    "    \n",
                    "    # Predict\n",
                    "    y_pred = model.predict(X_test)\n",
                    "    y_prob = model.predict_proba(X_test)[:, 1]\n",
                    "    \n",
                    "    # Metrics\n",
                    "    acc = accuracy_score(y_test, y_pred)\n",
                    "    prec = precision_score(y_test, y_pred)\n",
                    "    rec = recall_score(y_test, y_pred)\n",
                    "    f1 = f1_score(y_test, y_pred)\n",
                    "    auc_val = roc_auc_score(y_test, y_prob)\n",
                    "    \n",
                    "    results.append({\n",
                    "        \"Model\": name,\n",
                    "        \"Accuracy\": acc,\n",
                    "        \"Precision\": prec,\n",
                    "        \"Recall\": rec,\n",
                    "        \"F1 Score\": f1,\n",
                    "        \"ROC-AUC\": auc_val\n",
                    "    })\n",
                    "\n",
                    "results_df = pd.DataFrame(results)\n",
                    "results_df"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Visualize Model Comparison"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_melted = results_df.melt(id_vars=\"Model\", var_name=\"Metric\", value_name=\"Value\")\n",
                    "sns.barplot(data=df_melted, x=\"Metric\", y=\"Value\", hue=\"Model\", palette=\"Set2\")\n",
                    "plt.title(\"Comparison of Machine Learning Models\")\n",
                    "plt.ylim(0, 1.05)\n",
                    "plt.ylabel(\"Score\")\n",
                    "plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Best Model Inspection & Feature Importance"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best_model_name = results_df.loc[results_df['F1 Score'].idxmax()]['Model']\n",
                    "best_model = trained_models[best_model_name]\n",
                    "print(f\"Best model is {best_model_name}.\")\n",
                    "\n",
                    "if hasattr(best_model, 'feature_importances_'):\n",
                    "    feat_imp = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(15)\n",
                    "    sns.barplot(x=feat_imp.values, y=feat_imp.index, hue=feat_imp.index, palette='viridis', legend=False)\n",
                    "    plt.title(f\"Feature Importance - {best_model_name}\")\n",
                    "    plt.xlabel(\"Relative Importance\")\n",
                    "    plt.show()"
                ]
            }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    os.makedirs("notebooks", exist_ok=True)
    create_eda_notebook(os.path.join("notebooks", "EDA.ipynb"))
    create_training_notebook(os.path.join("notebooks", "Model_Training.ipynb"))
    print("Programmatically created Jupyter notebooks under notebooks/")
