import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from src.data_preprocessing import load_data, clean_data

def train_pipeline():
    # 1. Load and Clean
    print("Loading data...")
    df = load_data('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = clean_data(df)
    
    # 2. Encode
    print("Encoding data...")
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    # 3. Split
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Scale
    print("Scaling data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Train
    print("Training Logistic Regression...")
    model = LogisticRegression(class_weight='balanced', random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # 6. Evaluate
    print("\nModel Performance:")
    y_pred = model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred))
    
    # 7. Save
    print("Saving artifacts...")
    joblib.dump(model, 'models/churn_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("Done!")

if __name__ == "__main__":
    train_pipeline()