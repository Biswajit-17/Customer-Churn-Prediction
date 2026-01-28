# Customer Churn Prediction

## 📌 Project Overview
This project predicts whether a telecommunications customer will leave (churn) using a Logistic Regression model. It focuses on identifying at-risk customers (High Recall) to enable proactive retention strategies.

## 📂 Structure
- `data/`: Contains raw and processed datasets.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `src/`: Modular Python scripts for data preprocessing and training.
- `models/`: Saved `.pkl` models (Model + Scaler).

## 🛠️ Key Technical Decisions
1.  **Handling Imbalance:** Used `class_weight='balanced'` to handle the 74:26 class imbalance.
2.  **Leakage Prevention:** Split data into Train/Test *before* performing Standard Scaling.
3.  **Metric Selection:** Optimized for **Recall (80%)** to minimize False Negatives (missing a churning customer is costly).

## 🚀 How to Run
1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run the Training Pipeline:**
    ```bash
    python -m src.train_model
    ```

## 📊 Results
- **Accuracy:** ~75%
- **Recall (Churn Class):** ~80%
- **Key Insight:** Customers with **Month-to-Month** contracts and **Low Tenure** are at highest risk.