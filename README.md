# Cervical Cancer Risk Predictor

This is a Flask-based web application that uses a Random Forest machine learning model to predict the risk of cervical cancer based on patient demographics and medical history.

## Project Structure

- `app.py`: Main Flask application.
- `model.pkl`: Trained Random Forest model.
- `scaler.pkl`: StandardScaler used for feature scaling.
- `imputer.pkl`: SimpleImputer used for handling missing values.
- `templates/`: HTML templates for the web interface.
- `static/`: CSS and other static assets.
- `generate_assets.py`: Script to generate the model and preprocessing assets from the dataset.
- `cervical-cancer_csv.csv`: The dataset used for training.

## How to Run the Project

### 1. Install Dependencies

Ensure you have Python installed. Then, install the required packages using pip:

```bash
pip install -r requirements.txt
```

### 2. Run the Flask Application

Start the development server by running:

```bash
python app.py
```

The application will be available at `http://127.0.0.1:5000/`.

### 3. (Optional) Generate Assets

If you need to retrain the model or regenerate the `.pkl` files, run:

```bash
python generate_assets.py
```

## Features

- **Risk Assessment**: Input patient data to get a risk prediction (Low/High) and a confidence score.
- **Medical History Analysis**: Considers demographics, habits (smoking), contraceptives, and history of STDs.
- **Diagnostic Records**: Integrates previous screening results like Hinselmann, Schiller, and Citology tests.

---
Developed for MUJ ML Lab | Project Cervical Risk
