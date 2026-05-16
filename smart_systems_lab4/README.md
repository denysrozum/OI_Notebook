# Як підняти сервер FastAPI?
uvicorn app.main:app --reload

# Як викликати /train-model?
Потрібно зробити POST запит на ендпоінт `localhost:8000/train-model/` з query-параметром `model_name` із значенням `random_forest` або `logistic_regression`

# Як викликати /predict?
Потрібно зробити POST запит на ендпоінт `localhost:8000/predict/` з query-параметром `model_name` із значенням `random_forest` або `logistic_regression` і таким тілом запиту:
{
    "age": 2.537096956438295,
    "job": 3.049773310306496,
    "education": -0.2296552400556282,
    "default": 0,
    "balance": 0.9192627300519776,
    "housing": 0,
    "loan": 0,
    "day": -0.2322470110835078,
    "duration": 2.4363770298596514,
    "campaign": -0.255230501671162,
    "pdays": -0.4072182979332062,
    "previous": -0.3204128219555523,
    "marital_married": 0,
    "marital_single": 0,
    "contact_telephone": 1,
    "month_sin": -0.4999999999999998,
    "month_cos": -0.8660254037844388
}

# Короткий опис структури БД
`bank_data`: сирі дані клієнтів банку.
`cleaned_bank_data`: очищені та закодовані дані
`model_metrics`: метрики моделі (accuracy, f1-score, precision, recall)
`predictios`: результати тренування моделі
`inference_inputs`: вхідні параметри запитів на передбачення