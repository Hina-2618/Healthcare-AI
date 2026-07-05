from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

# ----------------------------------
# Create FastAPI App
# ----------------------------------
app = FastAPI(
    title="AI Healthcare Monitoring System",
    description="Heart Disease and Diabetes Prediction API",
    version="2.0"
)

# ----------------------------------
# Enable CORS
# ----------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------
# Load Trained Models
# ----------------------------------
heart_model = joblib.load("models/heart_model.pkl")
diabetes_model = joblib.load("models/diabetes_model.pkl")

# ----------------------------------
# Heart Disease Input Schema
# ----------------------------------
class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

# ----------------------------------
# Diabetes Input Schema
# ----------------------------------
class DiabetesData(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

# ----------------------------------
# Home API
# ----------------------------------
@app.get("/")
def home():
    return {
        "message": "AI Healthcare Monitoring API is Running Successfully!"
    }

# ----------------------------------
# Heart Disease Prediction API
# ----------------------------------
@app.post("/predict")
def predict(data: PatientData):

    df = pd.DataFrame([data.model_dump()])

    # Prediction
    prediction = heart_model.predict(df)[0]

    # Prediction Probability
    probability = heart_model.predict_proba(df)[0]

    # Probability of disease and healthy
    disease_probability = round(probability[0] * 100, 2)
    healthy_probability = round(probability[1] * 100, 2)

    if prediction == 0:

        result = "Heart Disease Detected"
        confidence = disease_probability

        if confidence >= 80:
            risk = "High"
        elif confidence >= 60:
            risk = "Medium"
        else:
            risk = "Low"

        recommendation = [
            "Consult a Cardiologist",
            "Reduce salt intake",
            "Exercise for at least 30 minutes daily",
            "Monitor blood pressure regularly",
            "Avoid smoking and alcohol",
            "Follow a heart-healthy diet"
        ]

    else:

        result = "No Heart Disease"
        confidence = healthy_probability
        risk = "Low"

        recommendation = [
            "Maintain a healthy lifestyle",
            "Exercise regularly",
            "Eat a balanced diet",
            "Stay hydrated",
            "Get regular health checkups"
        ]

    return {
        "prediction": result,
        "confidence": confidence,
        "risk_level": risk,
        "recommendation": recommendation
    }
# ----------------------------------
# Diabetes Prediction API
# ----------------------------------
@app.post("/predict/diabetes")
def predict_diabetes(data: DiabetesData):

    df = pd.DataFrame([data.model_dump()])

    # Prediction
    prediction = diabetes_model.predict(df)[0]

    # Prediction Probability
    if hasattr(diabetes_model, "predict_proba"):

        probability = diabetes_model.predict_proba(df)[0]

        no_diabetes_probability = round(probability[0] * 100, 2)
        diabetes_probability = round(probability[1] * 100, 2)

    else:
        no_diabetes_probability = 50.0
        diabetes_probability = 50.0

    if prediction == 1:

        result = "Diabetes Detected"
        confidence = diabetes_probability

        if confidence >= 80:
            risk = "High"
        elif confidence >= 60:
            risk = "Medium"
        else:
            risk = "Low"

        recommendation = [
            "Consult an Endocrinologist",
            "Monitor blood sugar regularly",
            "Reduce sugar intake",
            "Exercise for at least 30 minutes daily",
            "Maintain a healthy weight",
            "Follow your prescribed medication"
        ]

    else:

        result = "No Diabetes"
        confidence = no_diabetes_probability
        risk = "Low"

        recommendation = [
            "Maintain a healthy lifestyle",
            "Exercise regularly",
            "Eat a balanced diet",
            "Drink enough water",
            "Schedule regular health checkups"
        ]

    return {
        "prediction": result,
        "confidence": confidence,
        "risk_level": risk,
        "recommendation": recommendation
    }