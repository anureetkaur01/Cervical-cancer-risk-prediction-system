import pickle
import pandas as pd
import numpy as np

def verify():
    print("Verifying assets...")
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('imputer.pkl', 'rb') as f:
            imputer = pickle.load(f)
        
        print(f"Model type: {type(model)}")
        print(f"Scaler features: {scaler.n_features_in_}")
        print(f"Imputer features: {imputer.n_features_in_}")
        
        df = pd.read_csv('cervical-cancer_csv.csv')
        # Simple drop logic used in generate_assets.py
        threshold = 0.6
        df_filtered = df.loc[:, df.isnull().mean() < threshold]
        X = df_filtered.drop('Biopsy', axis=1)
        
        print(f"CSV features (after 60% drop): {len(X.columns)}")
        print(f"Features: {list(X.columns)}")
        
        if scaler.n_features_in_ == len(X.columns) and imputer.n_features_in_ == len(X.columns):
            print("SUCCESS: Assets and features are aligned.")
        else:
            print("FAILURE: Asset mismatch.")
            print(f"Expected {len(X.columns)}, but imputer has {imputer.n_features_in_} and scaler has {scaler.n_features_in_}")

    except Exception as e:
        print(f"Error during verification: {e}")

if __name__ == "__main__":
    verify()
