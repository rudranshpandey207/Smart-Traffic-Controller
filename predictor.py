import os
from dataclasses import dataclass

import joblib
import numpy as np
from tensorflow.keras.models import load_model


__all__ = ["TrafficPredictor", "load_predictor"]

FEATURES = [
    "density",
    "waiting_time",
    "pedestrians",
    "hour",
    "previous_congestion",
]


@dataclass
class TrafficPredictor:
    model: object
    scaler: object

    def predict(self, features: dict) -> float:
        row = np.array([[features[name] for name in FEATURES]], dtype=float)
        scaled = self.scaler.transform(row)
        prediction = float(self.model.predict(scaled, verbose=0)[0][0])
        return float(np.clip(prediction, 0, 100))


def load_predictor(model_path: str, scaler_path: str) -> TrafficPredictor | None:
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None
    model = load_model(model_path, compile=False)
    scaler = joblib.load(scaler_path)
    return TrafficPredictor(model=model, scaler=scaler)
