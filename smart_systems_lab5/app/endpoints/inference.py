import numpy as np
from fastapi import APIRouter, HTTPException
from sqlalchemy.orm import Session

from app.database.database import SessionDep
from app.database.models import InferenceInput, Prediction
from app.services.utils import name_model_class_mapping, load_model

router = APIRouter()


@router.post("/predict")
def predict(model_name: str, payload: dict, db: Session = SessionDep):
    model_name = model_name.lower()
    if model_name not in name_model_class_mapping:
        raise HTTPException(status_code=400, detail="Вказана модель не підтримується.")

    inference_input = InferenceInput(
        model=model_name,
        input_data=payload
    )
    db.add(inference_input)
    db.commit()
    db.refresh(inference_input)

    model = load_model(model_name)

    try:
        X = np.array([list(payload.values())], dtype=float)
    except Exception:
        raise HTTPException(status_code=400, detail="Некоректний формат вхідних даних.")

    y_pred = model.predict(X)[0]

    prediction_log = Prediction(
        model=model_name,
        actual_value=None,
        predicted_value=int(y_pred),
        source="inference",
    )
    db.add(prediction_log)
    db.commit()

    return {
        "status": "success",
        "model": model_name,
        "prediction": int(y_pred),
        "message": "Передбачення виконано і збережено."
    }