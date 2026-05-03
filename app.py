import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fuzzy_engine import FuzzyTrafficController
import predictor


LANES = ["North", "South", "East", "West"]
MODEL_PATH = os.path.join("saved_model", "traffic_model.keras")
SCALER_PATH = os.path.join("saved_model", "scaler.pkl")


st.set_page_config(
    page_title="Hybrid Intelligent Traffic Signal Controller",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_controller() -> FuzzyTrafficController:
    return FuzzyTrafficController()


@st.cache_resource
def load_predictor_cached():
    return predictor.load_predictor(MODEL_PATH, SCALER_PATH)


controller = load_controller()
predictor = load_predictor_cached()

if "history" not in st.session_state:
    st.session_state.history = []
if "sim_running" not in st.session_state:
    st.session_state.sim_running = False
if "prev_congestion" not in st.session_state:
    st.session_state.prev_congestion = {lane: 50.0 for lane in LANES}
if "last_priority" not in st.session_state:
    st.session_state.last_priority = "North"


def append_history(records: list[dict]) -> None:
    st.session_state.history.extend(records)
    st.session_state.history = st.session_state.history[-600:]


def congestion_label(score: float) -> str:
    if score < 35:
        return "Low"
    if score < 60:
        return "Moderate"
    if score < 80:
        return "High"
    return "Critical"


def apply_time_of_day_factor(green_time: float, time_of_day: str) -> float:
    factors = {
        "Morning": 1.1,
        "Afternoon": 1.0,
        "Evening": 1.15,
        "Night": 0.9,
    }
    factor = factors.get(time_of_day, 1.0)
    return float(np.clip(green_time * factor, 5, 120))


def confidence_score(predicted: float, previous: float) -> float:
    diff = abs(predicted - previous)
    return float(np.clip(100 - diff, 40, 100))


def pick_priority_lane(results: list[dict]) -> str:
    emergency_lanes = [lane for lane in results if lane["emergency"]]
    if emergency_lanes:
        return emergency_lanes[0]["lane"]

    def score(lane: dict) -> float:
        return (lane["green_time"] * 0.6) + (lane["predicted"] * 0.3) + (lane["waiting"] * 0.1)

    return max(results, key=score)["lane"]


def create_intersection_figure(active_lane: str, lane_states: list[dict]) -> go.Figure:
    color_map = {"active": "#00c853", "inactive": "#ff5252"}
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0.4, y0=0.0, x1=0.6, y1=1.0, fillcolor="#1f1f1f", line_width=0)
    fig.add_shape(type="rect", x0=0.0, y0=0.4, x1=1.0, y1=0.6, fillcolor="#1f1f1f", line_width=0)

    lane_positions = {
        "North": (0.5, 0.85),
        "South": (0.5, 0.15),
        "East": (0.85, 0.5),
        "West": (0.15, 0.5),
    }

    for lane in lane_states:
        x, y = lane_positions[lane["lane"]]
        is_active = lane["lane"] == active_lane
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(size=30, color=color_map["active"] if is_active else color_map["inactive"]),
                text=[lane["lane"]],
                textposition="bottom center",
                hovertemplate=(
                    "<b>%{text}</b><br>Density: %{customdata[0]}<br>Waiting: %{customdata[1]}s"
                    "<br>Predicted: %{customdata[2]:.1f}%<extra></extra>"
                ),
                customdata=[[lane["density"], lane["waiting"], lane["predicted"]]],
            )
        )

    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0, 1]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def predict_congestion_for_lane(
    lane: str, density: float, waiting: float, pedestrians: float, hour: int
) -> float:
    previous = st.session_state.prev_congestion.get(lane, 50.0)
    if predictor is None:
        return float(previous)
    features = {
        "density": density,
        "waiting_time": waiting,
        "pedestrians": pedestrians,
        "hour": hour,
        "previous_congestion": previous,
    }
    prediction = predictor.predict(features)
    st.session_state.prev_congestion[lane] = prediction
    return prediction


st.title("Hybrid Intelligent Traffic Signal Controller using Fuzzy Logic + Neural Network")

st.markdown(
    """
    <style>
    .metric-card {
        background: rgba(30, 30, 30, 0.6);
        border-radius: 16px;
        padding: 16px;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .stApp {
        background: radial-gradient(circle at 20% 20%, rgba(0,150,136,0.15), transparent 45%),
                    radial-gradient(circle at 80% 0%, rgba(255,87,34,0.12), transparent 40%);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if predictor is None:
    st.warning("Model not found. Run dataset_generator.py and train_model.py first.")

with st.sidebar:
    st.header("Control Panel")
    selected_lane = st.selectbox("Lane", LANES, index=LANES.index(st.session_state.last_priority))
    density = st.slider("Traffic Density", 0, 100, 55)
    waiting = st.slider("Waiting Time (sec)", 0, 180, 65)
    pedestrians = st.slider("Pedestrian Count", 0, 100, 40)
    time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
    emergency = st.toggle("Emergency Vehicle", value=False)

    st.divider()
    st.subheader("Simulation Mode")
    col_start, col_stop = st.columns(2)
    if col_start.button("START TRAFFIC SIMULATION"):
        st.session_state.sim_running = True
    if col_stop.button("STOP"):
        st.session_state.sim_running = False


manual_tab, simulation_tab, analytics_tab, about_tab = st.tabs(
    ["Controller", "Simulation", "Analytics", "About"]
)

with manual_tab:
    hour_of_day = {"Morning": 9, "Afternoon": 14, "Evening": 18, "Night": 22}[time_of_day]
    predicted = predict_congestion_for_lane(
        selected_lane, density, waiting, pedestrians, hour_of_day
    )
    baseline_prediction = density

    output = controller.compute(density, waiting, predicted, emergency)
    green_time = apply_time_of_day_factor(output["green_time"], time_of_day)
    alert_score = output["alert_score"]
    alert_text = congestion_label(alert_score)
    st.session_state.last_priority = selected_lane

    if emergency:
        st.error("Emergency vehicle detected. Priority override engaged.")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Current Density", f"{density:.0f}")
    kpi_cols[1].metric("Predicted Congestion", f"{predicted:.1f}%")
    kpi_cols[2].metric("Green Signal Time", f"{green_time:.1f} sec")
    kpi_cols[3].metric("Priority Lane", selected_lane)

    st.caption(f"Alert Level: {alert_text} | Confidence: {confidence_score(predicted, baseline_prediction):.1f}%")

    lane_state = [
        {
            "lane": selected_lane,
            "density": density,
            "waiting": waiting,
            "predicted": predicted,
        }
    ]
    st.plotly_chart(create_intersection_figure(selected_lane, lane_state), width="stretch")

    st.subheader("Hybrid Comparison")
    baseline_output = controller.compute(density, waiting, baseline_prediction, emergency)
    baseline_green = apply_time_of_day_factor(baseline_output["green_time"], time_of_day)
    st.write(
        f"Without Neural Net: {baseline_green:.1f} sec | With Neural Net: {green_time:.1f} sec"
    )

    if st.button("Log Decision", type="primary"):
        append_history(
            [
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "lane": selected_lane,
                    "density": density,
                    "waiting": waiting,
                    "pedestrians": pedestrians,
                    "predicted": predicted,
                    "green_time": green_time,
                    "alert_score": alert_score,
                    "priority": selected_lane,
                    "source": "manual",
                }
            ]
        )
        st.success("Decision logged to analytics history.")

with simulation_tab:
    sim_placeholder = st.empty()
    if st.session_state.sim_running:
        try:
            from streamlit import st_autorefresh

            st_autorefresh(interval=1000, key="traffic_autorefresh")
        except Exception:
            time.sleep(1)
            if hasattr(st, "rerun"):
                st.rerun()
            else:
                st.experimental_rerun()

        rng = np.random.default_rng()
        hour = datetime.now().hour
        lane_inputs = []
        for lane in LANES:
            lane_inputs.append(
                {
                    "lane": lane,
                    "density": float(rng.integers(0, 101)),
                    "waiting": float(rng.integers(0, 181)),
                    "pedestrians": float(rng.integers(0, 101)),
                    "emergency": bool(rng.choice([0, 0, 0, 1])),
                }
            )

        results = []
        for lane in lane_inputs:
            predicted = predict_congestion_for_lane(
                lane["lane"], lane["density"], lane["waiting"], lane["pedestrians"], hour
            )
            output = controller.compute(lane["density"], lane["waiting"], predicted, lane["emergency"])
            green_time = apply_time_of_day_factor(output["green_time"], time_of_day)
            results.append(
                {
                    "lane": lane["lane"],
                    "density": lane["density"],
                    "waiting": lane["waiting"],
                    "pedestrians": lane["pedestrians"],
                    "predicted": predicted,
                    "green_time": green_time,
                    "alert_score": output["alert_score"],
                    "emergency": lane["emergency"],
                }
            )

        priority_lane = pick_priority_lane(results)
        st.session_state.last_priority = priority_lane

        if any(lane["emergency"] for lane in results):
            st.error(f"Emergency override: {priority_lane} lane is cleared now.")

        with sim_placeholder.container():
            st.subheader("Live Intersection")
            st.plotly_chart(create_intersection_figure(priority_lane, results), width="stretch")
            st.dataframe(pd.DataFrame(results), width="stretch", hide_index=True)
            st.metric("Priority Lane", priority_lane)

        append_history(
            [
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "lane": row["lane"],
                    "density": row["density"],
                    "waiting": row["waiting"],
                    "pedestrians": row["pedestrians"],
                    "predicted": row["predicted"],
                    "green_time": row["green_time"],
                    "alert_score": row["alert_score"],
                    "priority": priority_lane,
                    "source": "simulation",
                }
                for row in results
            ]
        )
    else:
        st.info("Simulation is stopped. Use the sidebar to start.")

with analytics_tab:
    history = st.session_state.history
    if not history:
        st.info("No analytics yet. Log decisions or run simulation.")
    else:
        df = pd.DataFrame(history)
        st.subheader("Key Metrics")
        metrics = st.columns(4)
        metrics[0].metric("Avg Green Time", f"{df['green_time'].mean():.1f} sec")
        metrics[1].metric("Avg Predicted", f"{df['predicted'].mean():.1f}%")
        metrics[2].metric("Peak Alert", f"{df['alert_score'].max():.1f}")
        metrics[3].metric("Most Prioritized", df["priority"].mode().iat[0])

        st.subheader("Trends")
        col_left, col_right = st.columns(2)
        with col_left:
            fig_pred = px.line(df, x="timestamp", y="predicted", color="lane", markers=True)
            fig_pred.update_layout(title="Prediction History")
            st.plotly_chart(fig_pred, width="stretch")
        with col_right:
            fig_green = px.line(df, x="timestamp", y="green_time", color="lane", markers=True)
            fig_green.update_layout(title="Green Time History")
            st.plotly_chart(fig_green, width="stretch")

        col_left, col_right = st.columns(2)
        with col_left:
            fig_alert = px.line(df, x="timestamp", y="alert_score", color="lane", markers=True)
            fig_alert.update_layout(title="Congestion Alert Trend")
            st.plotly_chart(fig_alert, width="stretch")
        with col_right:
            priority_counts = df["priority"].value_counts().reset_index()
            priority_counts.columns = ["lane", "count"]
            fig_priority = px.bar(priority_counts, x="lane", y="count", color="lane")
            fig_priority.update_layout(title="Lane Priority Counts")
            st.plotly_chart(fig_priority, width="stretch")

        st.subheader("Export Analytics")
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="hybrid_traffic_analytics.csv",
            mime="text/csv",
        )

with about_tab:
    st.markdown(
        """
        ### What is Fuzzy Logic here?
        Fuzzy logic converts current traffic signals into linguistic terms and applies
        expert rules to compute the green duration.

        ### What is the Neural Network doing?
        The neural network predicts the next congestion level from historical patterns.

        ### Why Hybrid AI?
        The prediction improves the fuzzy controller by making it future-aware,
        not only reactive.

        ### Viva Notes
        - The neural model is trained on synthetic data.
        - The fuzzy rule base translates expert knowledge.
        - Hybrid control improves stability and throughput.
        """
    )
