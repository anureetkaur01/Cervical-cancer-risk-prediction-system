import pickle
import numpy as np

def inspect_asset(filename):
    print(f"\n{'='*20} {filename} {'='*20}")
    try:
        with open(filename, 'rb') as f:
            obj = pickle.load(f)
        
        print(f"Type: {type(obj)}")
        
        # Scikit-learn common attributes
        if hasattr(obj, 'n_features_in_'):
            print(f"Number of features input: {obj.n_features_in_}")
            
        if "scaler" in filename.lower():
            if hasattr(obj, 'mean_'):
                print(f"Means (first 5): {obj.mean_[:5]}...")
            if hasattr(obj, 'scale_'):
                print(f"Scales (first 5): {obj.scale_[:5]}...")
                
        elif "imputer" in filename.lower():
            if hasattr(obj, 'strategy'):
                print(f"Strategy: {obj.strategy}")
            if hasattr(obj, 'statistics_'):
                print(f"Imputed statistics (first 5): {obj.statistics_[:5]}...")
                
        elif "model" in filename.lower():
            if hasattr(obj, 'classes_'):
                print(f"Classes: {obj.classes_}")
            # Try to get parameters
            if hasattr(obj, 'get_params'):
                params = obj.get_params()
                print(f"Parameters: {list(params.keys())[:5]}... (total {len(params)})")

    except Exception as e:
        print(f"Error reading {filename}: {e}")

if __name__ == "__main__":
    for asset in ['scaler.pkl', 'imputer.pkl', 'model.pkl']:
        inspect_asset(asset)
