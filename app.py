import joblib
import traceback
import pandas as pd
from flask import Flask, render_template, request
import os

app = Flask(__name__, template_folder='templates', static_folder='static')

# ── Load model, scaler ─────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)


try:
    model_path = os.path.join(PARENT_DIR, 'model.pkl')
    feature_names_path = os.path.join(PARENT_DIR, 'feature_names.pkl')

    model = joblib.load(model_path)
    feature_names = joblib.load(feature_names_path) if os.path.exists(feature_names_path) else None

except Exception as e:
    print(f"FATAL: Failed to load model artifacts: {e}")
    model = None
    feature_names = None



# ── Feature Engineering Function ─────────────────────────────────────
def calculate_derived_features(age, ldl, hdl, sbp, dbp):
    """Calculate derived features — must match add_features() in notebook exactly"""
    cholesterol_ratio = ldl / hdl if hdl > 0 else 0
    pulse_pressure    = sbp - dbp
    pressure_load     = sbp * age / 100
    mean_bp           = (sbp + 2 * dbp) / 3

    return {
        'Cholesterol_Ratio': cholesterol_ratio,
        'Pulse_Pressure':    pulse_pressure,
        'Pressure_Load':     pressure_load,
        'Mean_BP':           mean_bp,
    }


# ── Recommendations Database ────────────────────────────────────────
def get_recommendations(prediction, age, gender, smoking, ldl, hdl, triglycerides, 
                        sbp, dbp, heart_rate, bs, bmi, creatinine, egfr, 
                        cholesterol_ratio, pulse_pressure, mean_bp, pressure_load):
    """
    Generate personalized recommendations based on patient data and prediction
    """
    recommendations = []
    
    # ══════════════════════════════════════════
    # LVH DETECTED
    # ══════════════════════════════════════════
    if prediction == 1:
        
        # 🔴 Core LVH recommendation
        recommendations.append({
            "title": "Urgent Cardiology Consultation Required",
            "description": "LVH has been detected based on clinical parameters. An immediate echocardiogram is necessary to assess left ventricular mass, wall thickness, and diastolic function.",
            "priority": "high"
        })
        
        # 🔴 Blood Pressure Management
        if sbp > 160 or dbp > 100:
            recommendations.append({
                "title": "Critical Hypertension - Emergency Review",
                "description": f"Your BP is {sbp}/{dbp} mmHg - critically elevated. This is a primary driver of LVH. Contact your doctor immediately to adjust antihypertensive therapy.",
                "priority": "high"
            })
        elif sbp > 140 or dbp > 90:
            recommendations.append({
                "title": "Severe Hypertension - Urgent Intervention",
                "description": f"Your BP is {sbp}/{dbp} mmHg. Target BP for LVH patients is <130/80 mmHg. Medication adjustment is likely needed.",
                "priority": "high"
            })
        elif sbp >= 130 or dbp >= 80:
            recommendations.append({
                "title": "Elevated Blood Pressure - Intensive Control",
                "description": f"Your BP is {sbp}/{dbp} mmHg. Strict BP control is essential to prevent further LVH progression.",
                "priority": "high"
            })
        
        # 🔴 Lipid Management
        if ldl > 130:
            recommendations.append({
                "title": "High LDL Cholesterol - Drug Therapy",
                "description": f"Your LDL is {ldl} mg/dL. LVH patients should target LDL <70 mg/dL. Statin therapy is strongly recommended.",
                "priority": "high"
            })
        elif ldl > 100:
            recommendations.append({
                "title": "Elevated LDL - Dietary Intervention",
                "description": f"Your LDL is {ldl} mg/dL. Reduce saturated fat intake and increase soluble fiber.",
                "priority": "medium"
            })
        
        if hdl < 40:
            recommendations.append({
                "title": "Low HDL Cholesterol - Cardioprotective Changes",
                "description": f"Your HDL is {hdl} mg/dL (low). Increase aerobic exercise to 150min/week and reduce refined carbohydrates.",
                "priority": "medium"
            })
        
        # 🔴 Metabolic & Glucose Control
        if bs > 140:
            recommendations.append({
                "title": "Severe Hyperglycemia - Compounded Cardiac Risk",
                "description": f"Your fasting glucose is {bs} mg/dL. Combined with LVH, this indicates high diabetic cardiomyopathy risk.",
                "priority": "high"
            })
        elif bs > 100:
            recommendations.append({
                "title": "Impaired Fasting Glucose - Diabetes Prevention",
                "description": f"Your fasting glucose is {bs} mg/dL. Adopt a low-glycemic diet and walk 30min daily.",
                "priority": "high"
            })
        
        # 🔴 BMI & Obesity
        if bmi > 30:
            recommendations.append({
                "title": "Obesity - Weight Reduction Critical",
                "description": f"Your BMI is {bmi:.1f} (obese). A 5-10% weight loss reduces BP and LV mass. Target: BMI <25.",
                "priority": "high"
            })
        elif bmi > 25:
            recommendations.append({
                "title": "Overweight - Weight Management Program",
                "description": f"Your BMI is {bmi:.1f}. Even modest weight loss improves LVH outcomes.",
                "priority": "medium"
            })
        
        # 🔴 Renal Function
        if egfr < 30:
            recommendations.append({
                "title": "Severe Chronic Kidney Disease (CKD Stage 4)",
                "description": f"Your eGFR is {egfr:.1f}. Nephrology referral is urgent; ACE-I/ARB therapy is essential.",
                "priority": "high"
            })
        elif egfr < 60:
            recommendations.append({
                "title": "Reduced Kidney Function - Cardioprotective Therapy",
                "description": f"Your eGFR is {egfr:.1f}. LVH with reduced renal function requires ACE-I or ARB.",
                "priority": "high"
            })
        
        # 🔴 Smoking Status
        if smoking == 'Yes':
            recommendations.append({
                "title": "Smoking - Immediate Cessation Required",
                "description": "Smoking directly increases LV workload. Smoking cessation is the single most important intervention.",
                "priority": "high"
            })
        
        # 🟡 Age-Related Risk
        if age > 70:
            recommendations.append({
                "title": "Advanced Age - Enhanced Screening",
                "description": f"At age {age}, annual echocardiograms and stress testing are essential.",
                "priority": "medium"
            })
        elif age > 60:
            recommendations.append({
                "title": "Older Adult - Regular Monitoring",
                "description": f"At age {age}, biennial echocardiograms and regular BP checks are recommended.",
                "priority": "medium"
            })
        
        # ✅ Lifestyle Summary
        recommendations.append({
            "title": "LVH Management Summary",
            "description": "Core interventions: (1) Strict BP control (<130/80), (2) Aggressive lipid management, (3) Diabetes prevention, (4) Weight optimization, (5) Sodium restriction (<2g/day), (6) Regular exercise (150min/week).",
            "priority": "high"
        })
    
    # ══════════════════════════════════════════
    # NORMAL - NO LVH DETECTED
    # ══════════════════════════════════════════
    else:
        
        # ✅ Core Normal result
        recommendations.append({
            "title": "No LVH Detected - Continue Prevention",
            "description": "Your clinical profile does not currently show evidence of LVH. Maintain healthy habits to prevent future development.",
            "priority": "low"
        })
        
        # 🟡 Blood Pressure Monitoring
        if sbp >= 130 or dbp >= 80:
            recommendations.append({
                "title": "Blood Pressure - Close Monitoring",
                "description": f"Your BP is {sbp}/{dbp} mmHg (elevated). Monitor regularly to prevent future LVH.",
                "priority": "medium"
            })
        
        # 🟡 Cholesterol Preventive
        if ldl > 100:
            recommendations.append({
                "title": "LDL Cholesterol - Preventive Action",
                "description": f"Your LDL is {ldl} mg/dL. Adopt a heart-healthy diet with plant-based foods and oily fish.",
                "priority": "medium"
            })
        
        # 🟡 Glucose Prevention
        if bs >= 100:
            recommendations.append({
                "title": "Fasting Glucose - Diabetes Risk Prevention",
                "description": f"Your fasting glucose is {bs} mg/dL. Reduce refined carbohydrates and increase activity.",
                "priority": "medium"
            })
        
        # 🟡 BMI Management
        if bmi > 25:
            recommendations.append({
                "title": "Weight Management - Preventive Focus",
                "description": f"Your BMI is {bmi:.1f}. Maintaining healthy weight prevents future hypertension.",
                "priority": "medium"
            })
        
        # 🟡 Kidney Function
        if egfr < 90:
            recommendations.append({
                "title": "eGFR - Baseline Monitoring",
                "description": f"Your eGFR is {egfr:.1f}. Annual checks are recommended.",
                "priority": "low"
            })
        
        # 🟡 Age-Related Prevention
        if age > 50:
            recommendations.append({
                "title": "Age 50+ - Annual Heart Screening",
                "description": f"At age {age}, annual BP checks and lipid panels are advisable.",
                "priority": "low"
            })
        
        # 🟡 Smoking Prevention
        if smoking == 'Yes':
            recommendations.append({
                "title": "Smoking - Cessation Program",
                "description": "Smoking significantly increases cardiovascular risk. Consider cessation programs.",
                "priority": "high"
            })
        
        # ✅ Lifestyle for Prevention
        recommendations.append({
            "title": "Preventive Lifestyle Recommendations",
            "description": "Maintain: (1) Regular aerobic exercise (150min/week), (2) Mediterranean diet, (3) Salt restriction (<2.3g/day), (4) Alcohol moderation, (5) Stress management, (6) Adequate sleep (7-9 hours).",
            "priority": "low"
        })
    
    return recommendations


# ── Routes ─────────────────────────────────────
@app.route('/')
def landing():
    """Landing page"""
    return render_template('landing.html')


@app.route('/form')
def form():
    """Form page"""
    return render_template('form.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # ① Validate and parse form inputs
        _NUMERIC_FIELDS = {
            'Age':                      (18,   120),
            'Bad Cholesterol (LDL)':    (30,   258),
            'Good Cholesterol (HDL)':   (20,    88),
            'Blood Sugar (Fasting)':    (50,   215),
            'Body Mass Index (BMI)':    (14,    46),
            'Systolic Blood Pressure':  (85,   208),
            'Diastolic Blood Pressure': (50,   127),
            'Heart Rate (BPM)':         (40,   114),
            'Triglycerides':            (30,   357),
            'Creatinine Level':         (0.3,  2.2),
            'Kidney Function (eGFR)':   (5,    141),
        }
        _CATEGORICAL_FIELDS = {
            'Gender':  {'M', 'F'},
            'Smoking': {'Yes', 'No'},
        }

        errors = []
        parsed = {}

        for field, allowed in _CATEGORICAL_FIELDS.items():
            val = request.form.get(field, '').strip()
            if not val:
                errors.append(f"'{field}' is required.")
            elif val not in allowed:
                errors.append(f"'{field}' must be one of {sorted(allowed)}.")

        for field, (lo, hi) in _NUMERIC_FIELDS.items():
            raw = request.form.get(field, '').strip()
            if not raw:
                errors.append(f"'{field}' is required.")
                continue
            if 'e' in raw.lower():
                errors.append(f"'{field}': scientific notation is not accepted.")
                continue
            try:
                val = float(raw)
            except ValueError:
                errors.append(f"'{field}' must be a number.")
                continue
            if not (lo <= val <= hi):
                errors.append(f"'{field}' must be between {lo} and {hi} (got {val}).")
                continue
            parsed[field] = val

        if errors:
            return "Invalid input: " + "; ".join(errors), 400

        age           = parsed['Age']
        ldl           = parsed['Bad Cholesterol (LDL)']
        hdl           = parsed['Good Cholesterol (HDL)']
        bs            = parsed['Blood Sugar (Fasting)']
        bmi           = parsed['Body Mass Index (BMI)']
        sbp           = parsed['Systolic Blood Pressure']
        dbp           = parsed['Diastolic Blood Pressure']
        heart_rate    = parsed['Heart Rate (BPM)']
        triglycerides = parsed['Triglycerides']
        creatinine    = parsed['Creatinine Level']
        egfr          = parsed['Kidney Function (eGFR)']
        gender        = request.form.get('Gender').strip()
        smoking       = request.form.get('Smoking').strip()
        
        # ② Calculate derived features (matches add_features() in notebook)
        derived = calculate_derived_features(age, ldl, hdl, sbp, dbp)

        # ③ Encode categoricals using LabelEncoder logic from notebook
        # Gender: LabelEncoder on ['F','M'] → F=0, M=1
        gender_0 = 1 if gender == 'F' else 0
        gender_1 = 1 if gender == 'M' else 0
        # Smoking: LabelEncoder on ['No','Yes'] → No=0, Yes=1
        smoking_0 = 1 if smoking == 'No' else 0
        smoking_1 = 1 if smoking == 'Yes' else 0
        # ④ Build feature DataFrame in exact column order used during training
        feature_row = {
            'Age':                      age,
            'Bad Cholesterol (LDL)':    ldl,
            'Good Cholesterol (HDL)':   hdl,
            'Blood Sugar (Fasting)':    bs,
            'Body Mass Index (BMI)':    bmi,
            'Systolic Blood Pressure':  sbp,
            'Diastolic Blood Pressure': dbp,
            'Heart Rate (BPM)':         heart_rate,
            'Triglycerides':            triglycerides,
            'Creatinine Level':         creatinine,
            'Kidney Function (eGFR)':   egfr,
            'Cholesterol_Ratio':        derived['Cholesterol_Ratio'],
            'Pulse_Pressure':           derived['Pulse_Pressure'],
            'Pressure_Load':            derived['Pressure_Load'],
            'Mean_BP':                  derived['Mean_BP'],
            'Gender_0':                 gender_0,
            'Gender_1':                 gender_1,
            'Smoking_0':                smoking_0,
            'Smoking_1':                smoking_1,
        }
        feature_df = pd.DataFrame([feature_row])

        # ⑤ DO NOT scale — the model (data.ipynb) was trained on raw unscaled values.
        #    scaler.pkl was fit in an earlier notebook cell but never applied to X_train.

        # ⑥ Final numpy array — column order must match training exactly
        expected_cols = feature_names if feature_names else [
            'Age', 'Bad Cholesterol (LDL)', 'Good Cholesterol (HDL)',
            'Blood Sugar (Fasting)', 'Body Mass Index (BMI)',
            'Systolic Blood Pressure', 'Diastolic Blood Pressure',
            'Heart Rate (BPM)', 'Triglycerides', 'Creatinine Level',
            'Kidney Function (eGFR)', 'Cholesterol_Ratio',
            'Pulse_Pressure', 'Pressure_Load', 'Mean_BP',
            'Gender_0', 'Gender_1', 'Smoking_0', 'Smoking_1'
        ]
        features = feature_df[expected_cols].values
        
        # ⑦ Make prediction
        if model is None:
            return "❌ Model not loaded. Please check model files.", 500

        prediction = model.predict(features)[0]

        # ⑧ Determine prediction label and confidence
        pred_label = 'LVH' if prediction == 1 else 'Normal'

        # ⑨ Get recommendations
        recommendations = get_recommendations(
            prediction, age, gender, smoking, ldl, hdl, triglycerides,
            sbp, dbp, heart_rate, bs, bmi, creatinine, egfr,
            derived['Cholesterol_Ratio'], derived['Pulse_Pressure'], derived['Mean_BP'],
            derived['Pressure_Load']
        )
        
        # ⑩ Prepare metrics for display
        metrics = [
            {
                'label': 'Systolic BP',
                'value': sbp,
                'unit': 'mmHg',
                'status': 'critical' if sbp > 160 else ('warning' if sbp > 140 else ('elevated' if sbp >= 130 else 'normal'))
            },
            {
                'label': 'LDL Cholesterol',
                'value': ldl,
                'unit': 'mg/dL',
                'status': 'critical' if ldl > 180 else ('warning' if ldl > 130 else ('elevated' if ldl > 100 else 'normal'))
            },
            {
                'label': 'HDL Cholesterol',
                'value': hdl,
                'unit': 'mg/dL',
                'status': 'critical' if hdl < 30 else ('warning' if hdl < 40 else 'normal')
            },
            {
                'label': 'Blood Sugar (Fasting)',
                'value': bs,
                'unit': 'mg/dL',
                'status': 'critical' if bs > 200 else ('warning' if bs > 140 else ('elevated' if bs > 100 else 'normal'))
            },
            {
                'label': 'BMI',
                'value': bmi,
                'unit': 'kg/m²',
                'status': 'critical' if bmi > 35 else ('warning' if bmi > 30 else ('elevated' if bmi > 25 else 'normal'))
            },
            {
                'label': 'Kidney Function',
                'value': egfr,
                'unit': 'mL/min',
                'status': 'critical' if egfr < 30 else ('warning' if egfr < 60 else 'normal')
            }
        ]
        
        # ⑪ Render results page with images
        return render_template('results.html',
            prediction=pred_label,
            theme='warning-theme' if pred_label == 'LVH' else 'safe-theme',
            metrics=metrics,
            recommendations=recommendations,
        )
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        print(traceback.format_exc())
        return "An error occurred while processing your request. Please check your inputs and try again.", 500
 
 
if __name__ == '__main__':
    print("="*50)
    print("🌍 Server running on http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, port=5000)


