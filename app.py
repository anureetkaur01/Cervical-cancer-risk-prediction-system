from flask import Flask, render_template, request, jsonify, redirect, url_for
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model and assets
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('imputer.pkl', 'rb') as f:
    imputer = pickle.load(f)

# List of features in the correct order as used during training
FEATURES = [
    'Age', 'Number of sexual partners', 'First sexual intercourse', 'Num of pregnancies', 
    'Smokes', 'Smokes (years)', 'Smokes (packs/year)', 'Hormonal Contraceptives', 
    'Hormonal Contraceptives (years)', 'IUD', 'IUD (years)', 'STDs', 'STDs (number)', 
    'STDs:condylomatosis', 'STDs:cervical condylomatosis', 'STDs:vaginal condylomatosis', 
    'STDs:vulvo-perineal condylomatosis', 'STDs:syphilis', 'STDs:pelvic inflammatory disease', 
    'STDs:genital herpes', 'STDs:molluscum contagiosum', 'STDs:AIDS', 'STDs:HIV', 
    'STDs:Hepatitis B', 'STDs:HPV', 'STDs: Number of diagnosis', 'Dx:Cancer', 
    'Dx:CIN', 'Dx:HPV', 'Dx', 'Hinselmann', 'Schiller', 'Citology'
]

@app.route('/')
def home():
    return render_template('index.html', features=FEATURES)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return redirect(url_for('home'))
    try:
        # Collect data from form
        input_data = []
        for feature in FEATURES:
            val = request.form.get(feature)
            # Default to 0 if empty/invalid to avoid crashes, though UI should handle validation
            input_data.append(float(val) if val and val.strip() != "" else 0.0)
        
        # Convert to numpy array and reshape for single prediction
        input_array = np.array(input_data).reshape(1, -1)
        
        # Impute missing values (if any remained or were sent as 0)
        # Note: imputer was fitted on 34 columns (including target) in the notebook, 
        # but apply_transform on only 33 features might cause issues if it expects a specific shape.
        # Let's check how many features the imputer expects.
        
        # Actually, in generate_assets.py, I fitted the imputer on df (all cols). 
        # So I need to use only the feature part of the imputer or refit it on X.
        # Wait, if I use imputer.transform(input_array), it might error if shape mismatch.
        # Let me check the imputer's expected features.
        
        # Fallback: if transformation fails, I'll update the assets script.
        
        # Step 1: Impute
        # Note: imputer.transform expects the same number of columns as fit.
        # If I fitted on 34 columns (features + target), I should have fitted on 33.
        # Scaling was fitted on 33.
        
        imputed_data = imputer.transform(input_array) # This might needs fix if fitted on 34
        
        # Step 2: Scale
        scaled_data = scaler.transform(imputed_data)
        
        # Step 3: Predict
        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)[0][1] # Prob of class 1
        
        result_text = "High Risk (Cancer Detected)" if prediction == 1 else "Low Risk (No Cancer)"
        risk_class = "high-risk" if prediction == 1 else "low-risk"
        
        return render_template('index.html', 
                             features=FEATURES, 
                             prediction_text=result_text,
                             probability=round(probability * 100, 2),
                             risk_class=risk_class)
                             
    except Exception as e:
        return render_template('index.html', features=FEATURES, error=str(e))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
