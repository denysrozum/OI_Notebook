from fastapi import APIRouter, HTTPException
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from app.config import settings
from app.database.database import SessionDep
from app.database.models import Prediction
from app.services.utils import load_dataset, prepare_X_y, save_model, name_model_class_mapping

router = APIRouter()


@router.post("/train-model")
async def train_model(model_name: str, db: Session = SessionDep):
    model_name = model_name.lower()
    if model_name not in name_model_class_mapping:
        raise HTTPException(status_code=400, detail="Вказана назва моделі не підтримується.")

    df = load_dataset(settings.CLEANED_DATA_TABLE_NAME)
    if df.empty:
        raise HTTPException(status_code=400, detail="Немає даних для тренування.")

    X, y = prepare_X_y(df)

    X_train, X_new_input, y_train, y_new_input = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )

    model_class = name_model_class_mapping[model_name]

    if model_name == "logistic_regression":
        model = model_class(random_state=42, max_iter=1000)
    else:
        model = model_class(random_state=42)

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)

    for actual, pred in zip(y_train, train_predictions):
        row = Prediction(
            model=model_name,
            actual_value=float(actual),
            predicted_value=float(pred),
            source="train"
        )
        db.add(row)

    db.commit()

    save_model(model, model_name)

    return {
        "status": "success",
        "model": model_name,
        "train_size": len(X_train),
        "new_input_size": len(X_new_input),
        "message": "Модель натреновано, predictions(source=train) збережено."
    }
