import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

# --- Load model and scaler ---
try:
    MODEL = joblib.load('random_forest_model.pkl')
    SCALER = joblib.load('feature_scaler.pkl')
    print("✅ Model and scaler loaded successfully")

    # Get the actual feature names from the trained model
    if hasattr(MODEL, "feature_names_in_"):
        ACTUAL_FEATURE_NAMES = list(MODEL.feature_names_in_)
        print(f"🧠 Model trained with {len(ACTUAL_FEATURE_NAMES)} features: {ACTUAL_FEATURE_NAMES}")
    else:
        ACTUAL_FEATURE_NAMES = None
        print("⚠️ Model has no 'feature_names_in_' attribute stored.")
except Exception as e:
    print(f"❌ Error loading model or scaler: {e}")
    MODEL = None
    SCALER = None
    ACTUAL_FEATURE_NAMES = None

# --- Preprocess input ---
def preprocess_input(input_data):
    """
    Transforms raw input into a scaled DataFrame matching the model's training.
    """
    FEATURE_ORDER = ACTUAL_FEATURE_NAMES if ACTUAL_FEATURE_NAMES else [
        'age', 'bmi', 'children', 'sex_female', 'sex_male', 'smoker_no',
        'smoker_yes', 'region_northeast', 'region_northwest', 'region_southeast',
        'region_southwest', 'smoker_age_interaction', 'smoker_bmi_interaction',
        'bmi_squared', 'age_squared', 'bmi_cat_normal', 'bmi_cat_obese',
        'bmi_cat_overweight', 'bmi_cat_underweight', 'age_grp_adult',
        'age_grp_middle_aged', 'age_grp_senior', 'age_grp_young'
    ]

    # Initialize all features to 0
    features = {f: 0 for f in FEATURE_ORDER}

    # Convert inputs
    age = float(input_data.get('age', 0))
    bmi = float(input_data.get('bmi', 0))
    children = float(input_data.get('children', 0))
    sex = input_data.get('sex', '').lower()
    smoker = input_data.get('smoker', '').lower()
    region = input_data.get('region', '').lower()
    smoker_val = 1 if smoker == 'yes' else 0

    # Numerical features
    features['age'] = age
    features['bmi'] = bmi
    features['children'] = children
    features['smoker_age_interaction'] = smoker_val * age
    features['smoker_bmi_interaction'] = smoker_val * bmi
    features['bmi_squared'] = bmi ** 2
    features['age_squared'] = age ** 2

    # One-hot encoding
    if sex == 'female': features['sex_female'] = 1
    if sex == 'male': features['sex_male'] = 1
    if smoker == 'no': features['smoker_no'] = 1
    if smoker == 'yes': features['smoker_yes'] = 1
    if region == 'northeast': features['region_northeast'] = 1
    if region == 'northwest': features['region_northwest'] = 1
    if region == 'southeast': features['region_southeast'] = 1
    if region == 'southwest': features['region_southwest'] = 1

    # BMI categories
    if bmi < 18.5: features['bmi_cat_underweight'] = 1
    elif bmi < 25: features['bmi_cat_normal'] = 1
    elif bmi < 30: features['bmi_cat_overweight'] = 1
    else: features['bmi_cat_obese'] = 1

    # Age groups
    if age < 35: features['age_grp_young'] = 1
    elif age < 50: features['age_grp_adult'] = 1
    elif age < 60: features['age_grp_middle_aged'] = 1
    else: features['age_grp_senior'] = 1

    # Create DataFrame in exact feature order
    df = pd.DataFrame([[features[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    # Scale all features exactly like training
    if SCALER:
        df_scaled = pd.DataFrame(SCALER.transform(df), columns=FEATURE_ORDER)
    else:
        df_scaled = df

    return df_scaled

# --- Prediction wrapper ---
def safe_predict(model, features):
    """Predict without feature name issues."""
    input_array = features.values.astype(np.float64)
    return float(model.predict(input_array)[0])

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/form')
def form_page():
    return render_template('form.html', form_data={}, prediction_text="")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.to_dict()
    print(f"📥 Received input: {data}")

    if not MODEL or not SCALER:
        return render_template('form.html',
                               prediction_text="❌ Model or Scaler not loaded.",
                               form_data=data,
                               disclaimer="Check server logs for errors.")

    try:
        processed_input = preprocess_input(data)
        prediction = safe_predict(MODEL, processed_input)
        if prediction < 0: prediction = 0.0
        prediction_text = f"${prediction:,.2f}"
        print(f"✅ Prediction successful: {prediction_text}")
    except Exception as e:
        prediction_text = f"❌ Prediction error: {str(e)}"
        print(f"❌ Prediction failed: {e}")

    return render_template('form.html',
                           prediction_text=prediction_text,
                           form_data=data,
                           disclaimer="This is an estimate based on a trained model.")

if __name__ == "__main__":
    app.run(debug=True)
