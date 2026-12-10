import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Student Employability Prediction API",
    description="REST microservice serving ML predictions for campus mock interview placement counseling.",
    version="1.0.0",
)

# Resolve serialized pipeline relative to repository root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "models", "student_employability_pipeline.joblib"),
    os.path.join(BASE_DIR, "student_employability_pipeline.joblib"),
]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), MODEL_CANDIDATES[0])
pipeline = joblib.load(MODEL_PATH)


class CandidateEvaluation(BaseModel):
    """Input schema for mock job interview Likert ratings (1-5)."""

    general_appearance: int = Field(..., ge=1, le=5, description="Professional appearance score (1-5)")
    manner_of_speaking: int = Field(..., ge=1, le=5, description="Speaking clarity & diction (1-5)")
    physical_condition: int = Field(..., ge=1, le=5, description="Energy & posture engagement (1-5)")
    mental_alertness: int = Field(..., ge=1, le=5, description="Cognitive agility & responsiveness (1-5)")
    self_confidence: int = Field(..., ge=1, le=5, description="Assertiveness & composure (1-5)")
    ability_to_present_ideas: int = Field(..., ge=1, le=5, description="Logical argument framing (1-5)")
    communication_skills: int = Field(..., ge=1, le=5, description="Interpersonal dialogue & listening (1-5)")
    student_performance_rating: int = Field(..., ge=1, le=5, description="Academic coursework rating (1-5)")


@app.get("/")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "Student Employability Classifier"}


@app.post("/predict")
def predict_employability(candidate: CandidateEvaluation):
    """Predict student employability and return probability + coaching recommendation."""
    try:
        data = candidate.model_dump() if hasattr(candidate, "model_dump") else candidate.dict()
        soft_skills = [
            data["general_appearance"],
            data["manner_of_speaking"],
            data["physical_condition"],
            data["mental_alertness"],
            data["self_confidence"],
            data["ability_to_present_ideas"],
            data["communication_skills"],
        ]
        data["soft_skills_composite"] = round(sum(soft_skills) / len(soft_skills), 3)

        input_df = pd.DataFrame([data])
        prediction = int(pipeline.predict(input_df)[0])
        probabilities = pipeline.predict_proba(input_df)[0]

        return {
            "prediction": "Employable" if prediction == 1 else "LessEmployable",
            "employable_probability": round(float(probabilities[1]), 4),
            "coaching_recommended": bool(prediction == 0 or probabilities[1] < 0.60),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
