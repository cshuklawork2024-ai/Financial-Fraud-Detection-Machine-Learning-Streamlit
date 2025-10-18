## DATASET  : https://drive.google.com/file/d/1CDobG3e-xWbWcAq6TTkSyJTaRX09MvfT/view?usp=sharing

# Financial Fraud Detection — Machine Learning & Explainable AI

A machine learning project that detects fraudulent financial transactions using **Random Forest** and **XGBoost**, enhanced with **SHAP explainability** for transparent and interpretable results.  
Built an interactive **Streamlit app** to visualize predictions and understand model behavior in real time.

---

## Objective
To develop an intelligent fraud detection system capable of:
- Identifying suspicious transactions with high accuracy.  
- Explaining *why* a transaction is flagged as fraud using explainable AI (SHAP).  
- Providing a user-friendly interface for testing and visualization.

---

## ⚙️ Strategy & Workflow

### 1. **Data Preprocessing**
- Handled missing values and standardized numeric features (`Time`, `Amount`) using **StandardScaler**.  
- Ensured proper scaling and feature alignment before feeding data into ML models.  
- Addressed potential class imbalance for fair model performance.

### 2. **Model Development**
- Implemented and compared:
  - **Random Forest Classifier** — interpretable and robust.  
  - **XGBoost Classifier** — high-performing gradient boosting model.  
- Tuned hyperparameters using `GridSearchCV` for optimized accuracy and F1-score.

### 3. **Evaluation Metrics**
- Used **Precision**, **Recall**, **F1-Score**, and **ROC-AUC** to evaluate performance.  
- Focused on reducing **false negatives** (missed frauds).

### 4. **Explainability with SHAP**
- Leveraged **SHAP (SHapley Additive exPlanations)** to interpret model decisions.  
- Generated summary and feature importance plots to identify key drivers of fraud.

### 5. **Streamlit Dashboard**
- Interactive web interface built with **Streamlit**:
  - Upload CSV files for predictions.  
  - Choose between Random Forest or XGBoost models.  
  - View top suspicious transactions ranked by fraud probability.  
  - Visualize SHAP feature importance interactively.

---

## Key Insights
- **Transaction Amount** and **Time** significantly influenced fraud detection.  
- **XGBoost** achieved slightly higher recall and precision than Random Forest.  
- SHAP explainability increased model transparency and stakeholder trust.

---

## Tech Stack
| Category | Tools |
|-----------|--------|
| Language | Python |
| Libraries | Pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib |
| Framework | Streamlit |
| Deployment | Joblib for model persistence |

---

## Results
- Developed an interpretable and high-accuracy fraud detection system.  
- Achieved strong precision-recall balance and transparent feature insights.  
- Ready for deployment and further integration into financial systems.

---

## How to Run the App
install streamlit in terminal
-> pip install streamlit

then run in terminal
-> streamlit run app.py


## Author
Chinmay Kumar
