import streamlit as st
import pandas as pd
import joblib

from sqlalchemy import create_engine


# retrainfn 


def retrain_model():
    # Load original dataset (if needed)
    import pandas as pd
    import os
    import kagglehub

    # Download Kaggle dataset (only once)
    path = kagglehub.dataset_download("fedesoriano/heart-failure-prediction")
    file_path = os.path.join(path, "heart.csv")

    original_df = pd.read_csv(file_path)

    # Load stored predictions from SQLite (if table exists)
    try:
        db_df = pd.read_sql("SELECT * FROM predictions", engine)
        
        # Convert Prediction column to HeartDisease (1 for disease, 0 for no disease)
        db_df["HeartDisease"] = db_df["Prediction"].apply(lambda x: 1 if x == "Heart Disease" else 0)
        
        # Remove extra columns not in original dataset
        db_df = db_df.drop(columns=["Prediction", "Confidence"], errors="ignore")
        
        # Merge both datasets
        full_df = pd.concat([original_df, db_df], ignore_index=True)
    except Exception as e:
        st.warning(f"No stored predictions found or error loading: {e}")
        full_df = original_df

    st.write(f"🧪 Total training samples after merging: {full_df.shape[0]}")

    # ------------------------------
    # Preprocessing
    # ------------------------------
    # Separate features and target
    X_df = full_df.drop("HeartDisease", axis=1)
    y = full_df["HeartDisease"]
    
    # Get categorical columns from features only (not target)
    categorical_cols = X_df.select_dtypes(include=["object"]).columns.tolist()

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer

    encoder = ColumnTransformer([
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols)
    ], remainder="passthrough")

    X = encoder.fit_transform(X_df)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ------------------------------
    # Train Multiple Models
    # ------------------------------
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from xgboost import XGBClassifier
    from sklearn.metrics import accuracy_score

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(probability=True),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(eval_metric='logloss')
    }

    results = {}

    for name, mdl in models.items():
        mdl.fit(X, y)
        predictions = mdl.predict(X)
        accuracy = accuracy_score(y, predictions)
        results[name] = accuracy

    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]

    # ------------------------------
    # Save Updated Model
    # ------------------------------
    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoder, "encoder.pkl")

    return best_model_name, results

# Create a database file (if not exists)
engine = create_engine("sqlite:///heart_predictions.db")

st.subheader("🔁 Retrain Model")

if st.button("Retrain using stored data"):
    st.info("⏳ Retraining model... Please wait...")
    best, scores = retrain_model()
    st.success(f"🎉 Retraining Complete! Best model: {best}")

    st.write("📊 Updated Model Scores:")
    st.write(scores)



# ------------------------------
# Load Model + Preprocessing Files
# ------------------------------
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

st.title("❤️ Heart Disease Prediction App")
st.write("Enter patient details below to check the risk of heart disease.")

# ------------------------------
# Input Fields
# ------------------------------
age = st.number_input("Age", min_value=10, max_value=120)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
resting_bp = st.number_input("Resting Blood Pressure", min_value=60, max_value=300)
cholesterol = st.number_input("Cholesterol Level", min_value=80, max_value=700)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", [0, 1])
resting_ecg = st.selectbox("Resting ECG Result", ["Normal", "ST", "LVH"])
max_hr = st.number_input("Maximum Heart Rate", min_value=60, max_value=250)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0, step=0.1)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# ------------------------------
# Prediction Button
# ------------------------------
if st.button("Predict"):
    input_data = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "ChestPainType": [chest_pain],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "RestingECG": [resting_ecg],
        "MaxHR": [max_hr],
        "ExerciseAngina": [exercise_angina],
        "Oldpeak": [oldpeak],
        "ST_Slope": [st_slope]
    })

    encoded_input = encoder.transform(input_data)
    scaled_input = scaler.transform(encoded_input)

    pred = model.predict(scaled_input)[0]
    prob = float(model.predict_proba(scaled_input)[0][1])

    # Save to DB
    stored_data = input_data.copy()
    stored_data["Prediction"] = "Heart Disease" if pred == 1 else "No Disease"
    stored_data["Confidence"] = round(prob, 3)

    stored_data.to_sql("predictions", engine, if_exists="append", index=False)

    # Output result to UI
    if pred == 1:
        st.error(f"⚠️ High Risk of Heart Disease! (Confidence: {prob:.2f})")
    else:
        st.success(f"✅ No Major Risk Detected (Confidence: {prob:.2f})")

st.subheader("📂 Saved Prediction Records")

if st.checkbox("Show stored records"):
    df_history = pd.read_sql("SELECT * FROM predictions", engine)
    st.dataframe(df_history)

