import os

import joblib
import pandas as pd
from fastapi import HTTPException
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.config import settings
from app.database.database import engine

MODELS_DIR = "models/"
PREDICTIONS_TABLE_NAME = "predictions"


def load_dataset(table_name: str = settings.CLEANED_DATA_TABLE_NAME) -> pd.DataFrame:
    df = pd.read_sql(f"SELECT * FROM {table_name}", engine)
    return df


def load_model(model_name: str):
    path = f"models/{model_name}.pkl"
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="Модель не знайдено.")


def prepare_X_y(df: pd.DataFrame):
    X = df.drop(["#", "y", "timestamp"], axis=1, errors="ignore")
    y = df["y"]
    return X, y


def save_predictions_log(model_name: str, y_true, y_pred, source: str = "train"):
    log_df = pd.DataFrame(
        {
            "model": model_name,
            "actual_value": y_true,
            "predicted_value": y_pred,
            "source": source,
        }
    )
    log_df.to_sql(PREDICTIONS_TABLE_NAME, engine, if_exists="append", index=False)


def save_model(model, model_name: str):
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    joblib.dump(model, model_path)
    return model_path


name_model_class_mapping = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}
