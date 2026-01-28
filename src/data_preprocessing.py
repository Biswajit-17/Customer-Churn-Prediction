import pandas as pd
import numpy as np

def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def clean_data(df):
    """
    Performs basic data cleaning:
    1. Convert TotalCharges to numeric.
    2. Drop rows with missing values.
    3. Drop the 'customerID' column (useless for prediction).
    """
    # Copy the df to avoid Setting WithCopy warnings
    df = df.copy()

    # 1. Convert TotalCharges to numeric (coerce errors to NaN)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # 2. Drop missing values (the 11 rows we found)
    df.dropna(inplace=True)

    # 3. Drop customerID (It's just a random ID, not a feature)
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    
    print(f"Data cleaned. New Shape: {df.shape}")
    return df