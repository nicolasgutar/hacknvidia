from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from script import make_core_pipeline, predict_icd9_labels_exact
import os
import sys

# --- 1. Global Model Initialization ---
# Load the model once when the application starts up (cold start).
# This makes subsequent inference requests very fast ("warm start").
try:
    print("Initializing CORe-clinical-diagnosis-prediction pipeline (This will take a moment...)")
    global_pipe = make_core_pipeline()
    print("Pipeline initialized successfully.")
except Exception as e:
    # If the model fails to load, log the error and ensure the app doesn't crash silently
    print(f"FATAL ERROR: Failed to load model pipeline: {e}", file=sys.stderr)
    global_pipe = None

# --- 2. API Schema Definitions ---

# Define the data structure expected in the POST request body
class NotesRequest(BaseModel):
    # Field to receive a list of clinical notes (strings)
    notes: List[str] = Field(
        ...,
        min_length=1,
        description="A list of one or more clinical notes (strings) for ICD-9 prediction."
    )
    # Optional parameters for filtering results (default values match the script)
    threshold: float = Field(0.30, ge=0.0, le=1.0, description="Minimum confidence score for a prediction.")
    topn: int = Field(10, ge=1, description="Maximum number of top predictions to return per note.")
    dedup: bool = Field(False, description="If true, remove duplicate exact labels (keeping the highest score).")


# --- 3. FastAPI App Initialization ---

# Cloud Run expects the app to be available globally
app = FastAPI(
    title="Clinical ICD-9 Prediction API",
    description="A service using the DATEXIS/CORe model to predict ICD-9 codes from clinical notes.",
    version="1.0.0"
)


# --- 4. API Endpoint Definition ---

@app.post("/predict_icd9")
def predict_diagnoses(request: NotesRequest):
    """
    Processes a list of clinical notes and returns the predicted ICD-9 codes.
    """
    if global_pipe is None:
        raise HTTPException(
            status_code=503,
            detail="Service Unavailable: Model pipeline failed to initialize."
        )

    if not request.notes:
        raise HTTPException(
            status_code=400,
            detail="Input validation failed: 'notes' field cannot be empty."
        )

    try:
        # Call the core logic with parameters from the request body
        predictions = predict_icd9_labels_exact(
            texts=request.notes,
            pipe=global_pipe,
            threshold=request.threshold,
            topn=request.topn,
            dedup=request.dedup
        )

        return {
            "status": "success",
            "predictions": predictions,
            "metadata": {
                "model": global_pipe.model.name_or_path,
                "note_count": len(request.notes),
                "threshold": request.threshold
            }
        }
    except Exception as e:
        # Catch unexpected errors during inference
        print(f"Inference error: {e}", file=sys.stderr)
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error during model inference."
        )

# Health check endpoint for Cloud Run
@app.get("/health")
def health_check():
    """A simple health check to ensure the service is running."""
    return {"status": "ok", "model_ready": global_pipe is not None}
