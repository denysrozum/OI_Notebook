from datetime import datetime
import os

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV

from app.config import settings
from app.database.database import engine


MODELS_DIR = "../models"

MODEL_METRICS_TABLE_NAME = "model_metrics"
PREDICTIONS_TABLE_NAME = "predictions"


if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)


name_model_class_mapping = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def train_model(model_name: str, table_name: str = settings.CLEANED_DATA_TABLE_NAME):
    model_name = model_name.lower()
    if model_name not in name_model_class_mapping:
        raise ValueError("Вказана назва моделі не підтримується.")

    df = load_dataset(table_name)
    X, y = prepare_X_y(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model_class = name_model_class_mapping[model_name]

    if model_name == "logistic_regression":
        model = model_class(random_state=42, max_iter=1000)
    else:
        model = model_class(random_state=42)

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    save_predictions_log(model_name, y_train, train_predictions, source="train")

    save_model(model, model_name)

    return {
        "status": "success",
        "message": "Модель успішно натренована, результати залоговано.",
    }


def validate_model(model_name: str, table_name: str = settings.CLEANED_DATA_TABLE_NAME):
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Модель '{model_name}' не знайдена у {MODELS_DIR}/")

    df = load_dataset(table_name)
    X, y = prepare_X_y(df)
    _, X_test, _, y_test = split_data(X, y)

    model = joblib.load(model_path)
    test_predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, test_predictions)
    f1 = f1_score(y_test, test_predictions)
    precision = precision_score(y_test, test_predictions)
    recall = recall_score(y_test, test_predictions)

    save_metrics(model_name, accuracy, f1, precision, recall)

    return {
        "status": "success",
        "message": "Модель успішно провалідована, метрики збережено.",
        "metrics": {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
        },
    }


def get_feature_importance(model_name: str, table_name: str = settings.CLEANED_DATA_TABLE_NAME):
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Модель '{model_name}' не знайдена.")

    model = joblib.load(model_path)

    # якщо модель не має атрибута важливостей
    if not hasattr(model, "feature_importances_"):
        return {
            "status": "error",
            "message": "Ця модель не підтримує аналіз важливості ознак.",
        }

    df = load_dataset(table_name)
    X = df.drop(["y", "timestamp", "#"], axis=1, errors="ignore")

    importance_df = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "status": "success",
        "features": importance_df.to_dict(orient="records"),
    }


def optimize_model(model_name: str = "random_forest", table_name: str = settings.CLEANED_DATA_TABLE_NAME):
    if model_name != "random_forest":
        raise ValueError("Оптимізація налаштована тільки для 'random_forest'.")

    df = load_dataset(table_name)
    X = df.drop(["y", "timestamp", "#"], axis=1, errors="ignore")
    y = df["y"]

    X_train, X_test, y_train, y_test = split_data(X, y)

    param_grid = {
        "n_estimators": [100, 200, 400, 600],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    base_model = RandomForestClassifier(random_state=42)

    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=50,
        cv=5,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)

    best_model = random_search.best_estimator_
    y_pred_optimized = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred_optimized)
    f1 = f1_score(y_test, y_pred_optimized)
    precision = precision_score(y_test, y_pred_optimized)
    recall = recall_score(y_test, y_pred_optimized)

    optimized_model_name = f"{model_name}_optimized"
    save_metrics(optimized_model_name, accuracy, f1, precision, recall)
    save_model(best_model, optimized_model_name)

    return {
        "status": "success",
        "message": f"Модель '{model_name}' успішно оптимізована.",
        "best_params": random_search.best_params_,
        "optimized_metrics": {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
        },
    }


def optimize_model_smote(model_name: str = "random_forest", table_name: str = settings.CLEANED_DATA_TABLE_NAME):
    if model_name != "random_forest":
        raise ValueError("Оптимізація налаштована тільки для 'random_forest'.")

    df = load_dataset(table_name)
    X = df.drop(["y", "timestamp", "#"], axis=1, errors="ignore")
    y = df["y"]

    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = ImbPipeline(
        steps=[
            ("smote", SMOTE(random_state=42)),
            ("model", RandomForestClassifier(random_state=42)),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200, 400, 600],
        "model__max_depth": [None, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }

    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=50,
        cv=5,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)

    best_pipeline = random_search.best_estimator_
    y_pred_optimized = best_pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred_optimized)
    f1 = f1_score(y_test, y_pred_optimized)
    precision = precision_score(y_test, y_pred_optimized)
    recall = recall_score(y_test, y_pred_optimized)

    optimized_model_name = f"{model_name}_smote_optimized"
    save_metrics(optimized_model_name, accuracy, f1, precision, recall)
    save_model(best_pipeline, optimized_model_name)

    return {
        "status": "success",
        "message": f"Модель '{model_name}' успішно оптимізована зі SMOTE.",
        "best_params": random_search.best_params_,
        "optimized_metrics": {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
        },
    }


def load_dataset(table_name: str = settings.CLEANED_DATA_TABLE_NAME) -> pd.DataFrame:
    df = pd.read_sql(f"SELECT * FROM {table_name}", engine)
    return df


def prepare_X_y(df: pd.DataFrame):
    X = df.drop(["#", "y", "timestamp"], axis=1, errors="ignore")
    y = df["y"]
    return X, y


def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )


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


def save_metrics(
    model_name: str,
    accuracy: float,
    f1: float,
    precision: float,
    recall: float,
):
    metrics_df = pd.DataFrame(
        {
            "model_name": [model_name],
            "validation_timestamp": [datetime.now()],
            "accuracy": [accuracy],
            "f1_score": [f1],
            "precision": [precision],
            "recall": [recall],
        }
    )
    metrics_df.to_sql(MODEL_METRICS_TABLE_NAME, engine, if_exists="append", index=False)


def save_model(model, model_name: str):
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    joblib.dump(model, model_path)
    return model_path


if __name__ == "__main__":
    print(train_model("logistic_regression"))
    # print(validate_model("logistic_regression"))
    # print(get_feature_importance("logistic_regression"))
    # print(optimize_model("random_forest"))
    # print(optim   ize_model_smote("random_forest"))
