from fastapi import FastAPI
from .endpoints.training import router as training_router
from .endpoints.inference import router as inference_router

app = FastAPI()

app.include_router(training_router)
app.include_router(inference_router)