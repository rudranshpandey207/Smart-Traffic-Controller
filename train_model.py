import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam


FEATURES = [
    "density",
    "waiting_time",
    "pedestrians",
    "hour",
    "previous_congestion",
]
TARGET = "next_congestion"


def load_dataset(path: str = "traffic_dataset.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Dataset not found. Run `python dataset_generator.py` first."
        )
    return pd.read_csv(path)


def build_model(input_dim: int) -> Sequential:
    model = Sequential(
        [
            Dense(32, activation="relu", input_shape=(input_dim,)),
            Dense(16, activation="relu"),
            Dense(8, activation="relu"),
            Dense(1, activation="linear"),
        ]
    )
    model.compile(optimizer=Adam(), loss="mse", metrics=["mae"])
    return model


def main() -> None:
    df = load_dataset()
    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_model(X_train_scaled.shape[1])
    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=16,
        verbose=1,
    )

    loss, mae = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Test MSE: {loss:.3f}")
    print(f"Test MAE: {mae:.3f}")

    os.makedirs("saved_model", exist_ok=True)
    model.save(os.path.join("saved_model", "traffic_model.keras"))
    joblib.dump(scaler, os.path.join("saved_model", "scaler.pkl"))
    print("Saved model and scaler in saved_model/")

    if history.history:
        print("Final training loss:", history.history["loss"][-1])


if __name__ == "__main__":
    main()
