from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Student Performance Prediction API")

# Enable CORS (as before)
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://exam-result-predictor-frontend.vercel.app"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your trained model
model = joblib.load("trained_decision_tree_model.joblib")

# Define request body
class StudentData(BaseModel):
    study_hours_per_day: float
    uses_ai: int
    ai_usage_time_minutes: float
    ai_dependency_score: float
    attendance_percentage: float
@app.get("/")
def root():
    return {"status": "ok"}
@app.post("/predict")
def predict(data: StudentData):
    # Make prediction
    features = [[
        data.study_hours_per_day,
        data.uses_ai,
        data.ai_usage_time_minutes,
        data.ai_dependency_score,
        data.attendance_percentage
    ]]
    pred = model.predict(features)[0]

    # Return JSON with the key the frontend expects
    return {"predicted_exam_score": float(pred)}
