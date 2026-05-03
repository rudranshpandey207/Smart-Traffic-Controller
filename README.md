# Hybrid Intelligent Traffic Signal Controller using Fuzzy Logic + Neural Network

## Project Overview

This project combines a neural network for congestion prediction and a fuzzy logic
controller for adaptive traffic signal timing. The neural model forecasts upcoming
congestion and the fuzzy system uses that prediction with live traffic conditions
to decide green durations, priority lane, and alert level.

## Core Idea (Hybrid Soft Computing)

- Neural Network: predicts next congestion (0-100) from recent traffic patterns.
- Fuzzy Logic: makes interpretable control decisions using current state + prediction.
- Result: proactive, explainable control rather than fixed timers.

## Features

- Four-way intersection simulation (North/South/East/West)
- Emergency override logic
- Prediction + green time KPI cards
- Hybrid comparison (with vs without neural net)
- Trend charts and CSV export
- Standalone simulation script (CLI)

## Project Structure

```
traffic_ai_controller/
│── app.py
│── fuzzy_engine.py
│── dataset_generator.py
│── train_model.py
│── predictor.py
│── traffic_simulation.py
│── requirements.txt
│── README.md
│── saved_model/
│   ├── traffic_model.keras
│   ├── scaler.pkl
```

## Fuzzy Logic Module

- Inputs: density, waiting time, predicted congestion, emergency
- Output: green signal duration
- Defuzzification: centroid method
- Rule base: 20+ rules for realistic behavior

## Neural Network Module

**Input features (5):**

1. density (0-100)
2. waiting_time (0-180)
3. pedestrians (0-100)
4. hour (0-23)
5. previous_congestion (0-100)

**Architecture:**

- Dense(32, relu)
- Dense(16, relu)
- Dense(8, relu)
- Dense(1, linear)

**Training:**

- Loss: MSE
- Optimizer: Adam
- Metric: MAE
- Epochs: 50
- Batch size: 16

## Dataset Generation

Synthetic dataset (5000 rows) uses a realistic formula with noise and rush-hour bonus:

```
next_congestion =
0.4 * density
0.2 * waiting_time_scaled
0.2 * pedestrians
0.1 * rush_hour_bonus
0.1 * previous_congestion
 + noise
```

Rush hour windows: 8-10 AM and 5-8 PM.

## How to Run (venv)

Create and activate the virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate dataset and train the model:

```bash
python dataset_generator.py
python train_model.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Standalone Simulation Script

Simulate traffic without the UI:

```bash
python traffic_simulation.py --steps 20 --sleep 1 --export sim_results.csv
```

## UI Highlights

- Current density, predicted congestion, green time, priority lane cards
- Hybrid comparison (with vs without neural net)
- Prediction, green time, and congestion trend charts
- CSV export of analytics
- Real-time simulation mode

## Troubleshooting

- Always run using the project venv, not Anaconda.
- If Streamlit fails due to missing modules, reinstall requirements in the venv:
  ```bash
  pip install -r requirements.txt
  ```
- If model files are missing, re-run dataset generation and training.

## Screenshots

_Add screenshots here._

## Viva Questions and Answers

**Q: Why use fuzzy logic instead of fixed timers?**
A: Fuzzy logic adapts to continuous traffic changes using expert rules.

**Q: What does the neural network add?**
A: It predicts upcoming congestion so the controller can act proactively.

**Q: How is the dataset created?**
A: Using a weighted formula with rush-hour bonuses and noise for realism.

**Q: How do you evaluate the model?**
A: With MSE and MAE on a test split.

## Future Improvements

- Multi-intersection coordination
- Reinforcement learning for signal optimization
- Live IoT traffic sensor integration
- Dynamic pedestrian phase timing
