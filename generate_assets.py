import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

def generate_assets():
    print("Loading data...")
    df = pd.read_csv('cervical-cancer_csv.csv')
    
    # 1. Drop columns with more than 60% missing values (matching typical preprocessing)
    threshold = 0.6
    df = df.loc[:, df.isnull().mean() < threshold]
    print(f"Columns after threshold drop: {len(df.columns)}")

    # 2. Separate features and target
    # Target column is 'Biopsy'
    X = df.drop('Biopsy', axis=1)
    y = df['Biopsy']
    
    # 3. Impute missing values with median on features only
    imputer = SimpleImputer(strategy='median')
    X_imputed_data = imputer.fit_transform(X)
    
    # Save the imputer
    with open('imputer.pkl', 'wb') as f:
        pickle.dump(imputer, f)
    print("imputer.pkl saved.")

    # 4. Scale features
    scaler = StandardScaler()
    X_scaled_data = scaler.fit_transform(X_imputed_data)
    
    # Save the scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("scaler.pkl saved.")
    
    # 5. Train Model (Random Forest as mentioned in warnings)
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled_data, y)
    
    # Save the model
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("model.pkl saved.")
    
    print(f"Number of features fitted: {X.shape[1]}")
    print("Asset generation complete.")

if __name__ == "__main__":
    generate_assets()

