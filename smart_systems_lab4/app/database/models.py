import datetime

from sqlalchemy import DateTime, func, JSON
from sqlalchemy.orm import mapped_column, Mapped

from .database import Base


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = {"extend_existing": True}

    __mapper_args__ = {"primary_key": ["model", "predicted_value", "source"]}

    model: Mapped[str] = mapped_column(nullable=False)
    actual_value: Mapped[float | None] = mapped_column(nullable=True)
    predicted_value: Mapped[float] = mapped_column(nullable=False)
    source: Mapped[str] = mapped_column(nullable=False)


class InferenceInput(Base):
    __tablename__ = "inference_inputs"
    __table_args__ = {"extend_existing": True}

    __mapper_args__ = {"primary_key": ["model", "created_at"]}

    model: Mapped[str] = mapped_column(nullable=False)
    input_data: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
