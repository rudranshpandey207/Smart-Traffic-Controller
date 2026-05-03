import numpy as np
import pandas as pd


def rush_hour_bonus(hour: int) -> float:
    if 8 <= hour <= 10 or 17 <= hour <= 20:
        return 10.0
    return 0.0


def generate_dataset(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    density = rng.integers(0, 101, size=rows)
    waiting = rng.integers(0, 181, size=rows)
    pedestrians = rng.integers(0, 101, size=rows)
    hour = rng.integers(0, 24, size=rows)
    previous_congestion = rng.integers(0, 101, size=rows)

    waiting_scaled = (waiting / 180.0) * 100.0
    rush_bonus = np.array([rush_hour_bonus(int(h)) for h in hour])

    base = (
        0.4 * density
        + 0.2 * waiting_scaled
        + 0.2 * pedestrians
        + 0.1 * rush_bonus
        + 0.1 * previous_congestion
    )
    noise = rng.normal(0, 5, size=rows)
    next_congestion = np.clip(base + noise, 0, 100)

    return pd.DataFrame(
        {
            "density": density,
            "waiting_time": waiting,
            "pedestrians": pedestrians,
            "hour": hour,
            "previous_congestion": previous_congestion,
            "next_congestion": next_congestion,
        }
    )


def main() -> None:
    df = generate_dataset()
    df.to_csv("traffic_dataset.csv", index=False)
    print("Generated traffic_dataset.csv with", len(df), "rows")


if __name__ == "__main__":
    main()
