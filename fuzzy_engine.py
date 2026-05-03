import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class FuzzyTrafficController:
    def __init__(self) -> None:
        self._build_universes()
        self._build_memberships()
        self._build_rules()
        self.system = ctrl.ControlSystem(self.rules)

    def _build_universes(self) -> None:
        self.density = ctrl.Antecedent(np.arange(0, 101, 1), "density")
        self.waiting = ctrl.Antecedent(np.arange(0, 181, 1), "waiting")
        self.predicted = ctrl.Antecedent(np.arange(0, 101, 1), "predicted")
        self.green_time = ctrl.Consequent(np.arange(5, 121, 1), "green_time")

    def _build_memberships(self) -> None:
        self.density["low"] = fuzz.trapmf(self.density.universe, [0, 0, 20, 45])
        self.density["medium"] = fuzz.trimf(self.density.universe, [30, 50, 70])
        self.density["high"] = fuzz.trapmf(self.density.universe, [55, 75, 100, 100])

        self.waiting["short"] = fuzz.trapmf(self.waiting.universe, [0, 0, 25, 60])
        self.waiting["medium"] = fuzz.trimf(self.waiting.universe, [45, 90, 135])
        self.waiting["long"] = fuzz.trapmf(self.waiting.universe, [120, 150, 180, 180])

        self.predicted["low"] = fuzz.trapmf(self.predicted.universe, [0, 0, 25, 45])
        self.predicted["medium"] = fuzz.trimf(self.predicted.universe, [35, 55, 75])
        self.predicted["high"] = fuzz.trapmf(self.predicted.universe, [65, 80, 100, 100])

        self.green_time["very_short"] = fuzz.trapmf(self.green_time.universe, [5, 5, 10, 20])
        self.green_time["short"] = fuzz.trimf(self.green_time.universe, [15, 30, 45])
        self.green_time["medium"] = fuzz.trimf(self.green_time.universe, [40, 55, 70])
        self.green_time["long"] = fuzz.trimf(self.green_time.universe, [65, 85, 100])
        self.green_time["very_long"] = fuzz.trapmf(self.green_time.universe, [90, 105, 120, 120])

    def _build_rules(self) -> None:
        d = self.density
        w = self.waiting
        p = self.predicted
        g = self.green_time

        self.rules = [
            ctrl.Rule(p["high"] & d["high"], g["very_long"]),
            ctrl.Rule(p["high"] & w["long"], g["very_long"]),
            ctrl.Rule(p["high"] & w["medium"], g["long"]),
            ctrl.Rule(p["high"] & d["medium"], g["long"]),
            ctrl.Rule(p["medium"] & d["high"], g["long"]),
            ctrl.Rule(p["medium"] & w["long"], g["long"]),
            ctrl.Rule(p["medium"] & w["medium"], g["medium"]),
            ctrl.Rule(p["medium"] & w["short"], g["short"]),
            ctrl.Rule(p["low"] & d["low"] & w["short"], g["very_short"]),
            ctrl.Rule(p["low"] & d["low"] & w["medium"], g["short"]),
            ctrl.Rule(p["low"] & d["medium"] & w["short"], g["short"]),
            ctrl.Rule(p["low"] & d["high"], g["medium"]),
            ctrl.Rule(d["high"] & w["long"], g["very_long"]),
            ctrl.Rule(d["high"] & w["medium"], g["long"]),
            ctrl.Rule(d["high"] & w["short"], g["long"]),
            ctrl.Rule(d["medium"] & w["long"], g["long"]),
            ctrl.Rule(d["medium"] & w["medium"], g["medium"]),
            ctrl.Rule(d["medium"] & w["short"], g["short"]),
            ctrl.Rule(d["low"] & w["long"], g["medium"]),
            ctrl.Rule(d["low"] & w["medium"], g["short"]),
            ctrl.Rule(d["low"] & w["short"], g["very_short"]),
            ctrl.Rule(p["high"] & d["low"] & w["long"], g["long"]),
            ctrl.Rule(p["low"] & w["long"], g["medium"]),
            ctrl.Rule(p["medium"] & d["low"] & w["short"], g["short"]),
        ]

    def compute(
        self, density: float, waiting: float, predicted: float, emergency: bool
    ) -> dict:
        if emergency:
            green_time = float(np.max(self.green_time.universe))
            alert_score = self._alert_score(density, waiting, predicted)
            return {
                "green_time": green_time,
                "alert_score": alert_score,
            }

        simulator = ctrl.ControlSystemSimulation(self.system)
        simulator.input["density"] = density
        simulator.input["waiting"] = waiting
        simulator.input["predicted"] = predicted
        simulator.compute()

        green_time = float(simulator.output["green_time"])
        alert_score = self._alert_score(density, waiting, predicted)
        return {
            "green_time": green_time,
            "alert_score": alert_score,
        }

    def _alert_score(self, density: float, waiting: float, predicted: float) -> float:
        density_score = np.clip(density, 0, 100)
        waiting_score = np.clip((waiting / 180.0) * 100.0, 0, 100)
        predicted_score = np.clip(predicted, 0, 100)
        combined = (0.4 * density_score) + (0.2 * waiting_score) + (0.4 * predicted_score)
        return float(np.clip(combined, 0, 100))
