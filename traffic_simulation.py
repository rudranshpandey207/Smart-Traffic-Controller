import argparse
import time
from datetime import datetime

import numpy as np
import pandas as pd

from fuzzy_engine import FuzzyTrafficController
from predictor import load_predictor


LANES = ["North", "South", "East", "West"]
MODEL_PATH = "saved_model/traffic_model.keras"
SCALER_PATH = "saved_model/scaler.pkl"


def lane_state(rng: np.random.Generator) -> dict:
    return {
        "density": float(rng.integers(0, 101)),
        "waiting": float(rng.integers(0, 181)),
        "pedestrians": float(rng.integers(0, 101)),
        "emergency": bool(rng.choice([0, 0, 0, 1])),
    }


def pick_priority(results: list[dict]) -> str:
    emergency_lanes = [lane for lane in results if lane["emergency"]]
    if emergency_lanes:
        return emergency_lanes[0]["lane"]

    def score(lane: dict) -> float:
        return (lane["green_time"] * 0.6) + (lane["predicted"] * 0.3) + (lane["waiting"] * 0.1)

    return max(results, key=score)["lane"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid traffic simulation.")
    parser.add_argument("--steps", type=int, default=20, help="Number of simulation steps.")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds between steps.")
    parser.add_argument("--export", type=str, default="", help="CSV file to export results.")
    args = parser.parse_args()

    controller = FuzzyTrafficController()
    predictor = load_predictor(MODEL_PATH, SCALER_PATH)
    if predictor is None:
        raise RuntimeError("Model not found. Run train_model.py first.")

    rng = np.random.default_rng(42)
    prev_congestion = {lane: 50.0 for lane in LANES}
    records = []

    for step in range(1, args.steps + 1):
        hour = datetime.now().hour
        lane_inputs = {lane: lane_state(rng) for lane in LANES}
        results = []

        for lane, inputs in lane_inputs.items():
            features = {
                "density": inputs["density"],
                "waiting_time": inputs["waiting"],
                "pedestrians": inputs["pedestrians"],
                "hour": hour,
                "previous_congestion": prev_congestion[lane],
            }
            predicted = predictor.predict(features)
            prev_congestion[lane] = predicted
            output = controller.compute(
                inputs["density"], inputs["waiting"], predicted, inputs["emergency"]
            )
            results.append(
                {
                    "lane": lane,
                    "density": inputs["density"],
                    "waiting": inputs["waiting"],
                    "pedestrians": inputs["pedestrians"],
                    "emergency": inputs["emergency"],
                    "predicted": predicted,
                    "green_time": output["green_time"],
                    "alert_score": output["alert_score"],
                }
            )

        priority_lane = pick_priority(results)
        stamp = datetime.now().strftime("%H:%M:%S")
        print(f"Step {step:02d} [{stamp}] Priority: {priority_lane}")
        for row in results:
            print(
                f"  {row['lane']:<5} dens={row['density']:<4.0f} wait={row['waiting']:<4.0f} "
                f"pred={row['predicted']:<6.1f} green={row['green_time']:<6.1f} "
                f"em={int(row['emergency'])}"
            )

        records.extend(
            {
                "timestamp": stamp,
                "step": step,
                "priority": priority_lane,
                **row,
            }
            for row in results
        )

        time.sleep(max(args.sleep, 0.0))

    if args.export:
        pd.DataFrame(records).to_csv(args.export, index=False)
        print(f"Saved simulation results to {args.export}")


if __name__ == "__main__":
    main()
