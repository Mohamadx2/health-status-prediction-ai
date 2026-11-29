"""
Health Status Prediction AI Project
===================================
A Streamlit application that estimates health status, calculates metabolic needs,
projects weight change, and visualizes trends from daily activity and food inputs.
Designed for manual entry when smartwatch APIs are unavailable.

Core capabilities:
- Mifflin-St Jeor BMR + activity-adjusted TDEE
- Structured food logging by category with calorie estimates
- AI-style prediction of calorie differences (intake vs burned / TDEE)
- Composite Health Score (0-100) with component breakdown
- Weight-loss trajectory projection under a chosen calorie target
- Interactive diagrams (Plotly) for historical and projected metrics
- Synthetic history generator for demonstration
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Ensure local imports work
sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    mifflin_st_jeor_bmr,
    calculate_tdee,
    estimate_steps_calories,
    project_weight_loss,
    compute_health_score,
    generate_synthetic_history,
    predict_future_health_trend,
    FOOD_DATABASE,
    get_all_food_items,
    calculate_food_calories,
    predict_calorie_difference,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Health Status AI Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("❤️ Health Status Prediction AI")
st.markdown(
    """
    Predict overall health status and weight-change trajectories from daily 
    activity metrics **and structured food logging**.  
    Manual input is the primary path; smartwatch integrations can be added later.
    """
)

# ---------------------------------------------------------------------------
# Sidebar – User profile & activity metrics
# ---------------------------------------------------------------------------
st.sidebar.header("👤 User Profile")

col1, col2 = st.sidebar.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=15, max_value=90, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
with col2:
    height_cm = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.5)
    weight_kg = st.number_input("Current Weight (kg)", min_value=35.0, max_value=200.0, value=75.0, step=0.1)

activity_level = st.sidebar.selectbox(
    "Typical Activity Level",
    options=["sedentary", "lightly_active", "moderately_active", "very_active", "extra_active"],
    index=2,
    help="Used for TDEE estimation when detailed activity data is limited."
)

st.sidebar.header("📅 Today's Activity Metrics")
steps = st.sidebar.number_input("Steps today", min_value=0, max_value=50000, value=8500, step=100)
active_minutes = st.sidebar.number_input("Active minutes (moderate+)", min_value=0, max_value=300, value=35)
sleep_hours = st.sidebar.slider("Sleep last night (hours)", min_value=3.0, max_value=12.0, value=7.2, step=0.1)

with st.sidebar.expander("Advanced / Optional"):
    calories_burned_manual = st.number_input(
        "Calories burned (if known from device)", 
        min_value=0, max_value=6000, value=0,
        help="Leave 0 to auto-estimate from steps + activity."
    )
    goal_weight = st.number_input("Goal weight (kg)", min_value=35.0, max_value=200.0, value=70.0, step=0.1)
    target_deficit = st.slider("Desired daily calorie deficit (kcal)", 0, 1000, 400, step=50)
    use_food_log_for_intake = st.checkbox(
        "Use Food Log total as Calories Intake", 
        value=True,
        help="If checked, the sum from the Food Log tab replaces the manual calorie intake number."
    )

# ---------------------------------------------------------------------------
# Core metabolic calculations (independent of food log)
# ---------------------------------------------------------------------------
bmr = mifflin_st_jeor_bmr(weight_kg, height_cm, age, gender)
tdee = calculate_tdee(bmr, activity_level)

if calories_burned_manual > 0:
    calories_burned = float(calories_burned_manual)
else:
    steps_cals = estimate_steps_calories(steps, weight_kg)
    activity_cals = active_minutes * 5.5
    calories_burned = tdee * 0.7 + steps_cals * 0.4 + activity_cals
    calories_burned = max(calories_burned, bmr * 1.1)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🍽️ Food Log & Calorie AI",
    "📊 Dashboard", 
    "📉 Weight Projection", 
    "📈 History & Trends", 
    "ℹ️ Methodology"
])

# ==================== TAB 1: Food Log & Calorie Difference AI ====================
with tab1:
    st.subheader("Daily Food Log")
    st.markdown(
        "Select common foods by category. Quantities are in the units shown "
        "(e.g., 1 plate of spaghetti, 1 cup of coffee). Custom calories can be added."
    )

    # Initialize session state for logged foods
    if "food_log" not in st.session_state:
        st.session_state.food_log = []

    # Food selection UI
    all_items = get_all_food_items()
    categories = list(FOOD_DATABASE.keys())

    c_left, c_right = st.columns([2, 1])

    with c_left:
        selected_category = st.selectbox("Category", categories)
        foods_in_cat = [item for item in all_items if item["category"] == selected_category]
        food_labels = [f["label"] for f in foods_in_cat]
        selected_label = st.selectbox("Food item", food_labels)

        selected_food = next(f for f in foods_in_cat if f["label"] == selected_label)
        default_qty = 1.0
        quantity = st.number_input(
            f"Quantity ({selected_food['unit']})",
            min_value=0.25, max_value=10.0, value=default_qty, step=0.25
        )

        # Custom override for "Custom item"
        custom_kcal = None
        if "Custom item" in selected_food["name"]:
            custom_kcal = st.number_input("Enter calories for this custom item", min_value=0, max_value=2000, value=150)

        if st.button("➕ Add to today's log", type="primary"):
            entry = {
                "category": selected_food["category"],
                "name": selected_food["name"],
                "kcal_per_unit": custom_kcal if custom_kcal is not None else selected_food["kcal_per_unit"],
                "quantity": quantity,
                "unit": selected_food["unit"]
            }
            st.session_state.food_log.append(entry)
            st.success(f"Added: {entry['name']} × {quantity}")

    with c_right:
        st.markdown("#### Quick actions")
        if st.button("🗑️ Clear entire log"):
            st.session_state.food_log = []
            st.rerun()
        st.caption("Tip: Add multiple items across categories to build a realistic daily total.")

    # Calculate from current log
    food_result = calculate_food_calories(st.session_state.food_log)
    food_total = food_result["total_kcal"]

    # Display current log
    st.markdown("---")
    st.markdown(f"#### Today's logged items  ·  **Total ≈ {food_total:.0f} kcal**")

    if food_result["items"]:
        log_df = pd.DataFrame(food_result["items"])
        st.dataframe(
            log_df[["category", "name", "quantity", "kcal"]],
            use_container_width=True,
            hide_index=True
        )

        # Category breakdown chart
        if food_result["by_category"]:
            cat_df = pd.DataFrame({
                "Category": list(food_result["by_category"].keys()),
                "kcal": list(food_result["by_category"].values())
            })
            fig_cat = px.pie(
                cat_df, values="kcal", names="Category",
                title="Calorie distribution by food category",
                hole=0.35
            )
            fig_cat.update_layout(height=320, margin=dict(t=40, b=20))
            st.plotly_chart(fig_cat, use_container_width=True)
    else:
        st.info("No foods logged yet. Select items above and click **Add to today's log**.")

    # ---- AI Calorie Difference Prediction ----
    st.markdown("---")
    st.subheader("🤖 AI Calorie Difference Prediction")

    # Decide which intake value to use
    if use_food_log_for_intake and food_total > 0:
        effective_intake = food_total
        intake_source = "Food Log total"
    else:
        # fallback manual (we keep a small manual input here for flexibility)
        effective_intake = st.number_input(
            "Manual total calories intake (used when Food Log is empty or checkbox unchecked)",
            min_value=800, max_value=6000, value=2100, step=50, key="manual_intake_fallback"
        )
        intake_source = "Manual entry"

    diff = predict_calorie_difference(
        food_total=effective_intake,
        estimated_burned=calories_burned,
        tdee=tdee,
        target_deficit=target_deficit
    )

    # Metrics row
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Effective Intake", f"{effective_intake:.0f} kcal", intake_source)
    d2.metric("Estimated Burned", f"{calories_burned:.0f} kcal")
    d3.metric("Balance (In − Out)", f"{diff['balance_kcal']:+.0f} kcal", diff["status"])
    d4.metric("vs Target Intake", f"{diff['vs_target_kcal']:+.0f} kcal")

    # Status card
    st.markdown(f"**Status:** {diff['status']}")
    st.markdown(f"**Outlook:** {diff['outlook']}")
    st.markdown(f"**Approximate predicted daily weight change:** {diff['predicted_daily_kg_change']:+.3f} kg (very rough estimate)")

    for rec in diff["recommendations"]:
        st.info(rec)

    # Simple visual: intake vs burned vs target
    comparison_df = pd.DataFrame({
        "Metric": ["Food / Intake", "Estimated Burned", "TDEE (maintenance)", f"Target (TDEE − {target_deficit})"],
        "kcal": [effective_intake, calories_burned, tdee, tdee - target_deficit]
    })
    fig_comp = px.bar(
        comparison_df, x="Metric", y="kcal",
        title="Intake vs Expenditure Comparison",
        color="Metric",
        color_discrete_sequence=["#ff7f0e", "#d62728", "#1f77b4", "#2ca02c"]
    )
    fig_comp.update_layout(showlegend=False, height=360)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.caption(
        "Calorie values in the food database are approximate averages for educational purposes. "
        "Actual products vary by brand, recipe, and portion size. The difference prediction is a "
        "simple energy-balance model, not medical advice."
    )

# Set the global calories_intake used by the rest of the app
calories_intake = effective_intake if (use_food_log_for_intake and food_total > 0) else (
    st.session_state.get("manual_intake_fallback", 2100)
)

# ==================== TAB 2: Dashboard ====================
with tab2:
    st.subheader("Current Health Snapshot")

    health = compute_health_score(
        steps=steps,
        calories_burned=calories_burned,
        calories_intake=calories_intake,
        sleep_hours=sleep_hours,
        active_minutes=active_minutes,
        weight_kg=weight_kg,
        height_cm=height_cm,
        age=age,
        gender=gender,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Health Score", f"{health['total_score']}/100", health["status"])
    m2.metric("BMI", f"{health['bmi']}", 
              "Normal" if 18.5 <= health['bmi'] < 25 else "Outside ideal range")
    m3.metric("BMR", f"{bmr:.0f} kcal")
    m4.metric("Estimated TDEE", f"{tdee:.0f} kcal")

    st.markdown("---")

    c1, c2 = st.columns([1, 1.2])

    with c1:
        st.markdown("#### Component Scores")
        comp = health["component_scores"]
        for name, val in comp.items():
            st.progress(min(val / 25, 1.0), text=f"{name.capitalize()}: {val:.0f}")
        st.info(health["interpretation"])

    with c2:
        st.markdown("#### Energy Balance Today")
        balance = calories_intake - calories_burned
        fig_bal = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=balance,
            delta={"reference": 0, "increasing": {"color": "orange"}, "decreasing": {"color": "green"}},
            title={"text": "Intake − Burned (kcal)"},
            gauge={
                "axis": {"range": [-1000, 1000]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [-1000, -300], "color": "lightgreen"},
                    {"range": [-300, 200], "color": "lightyellow"},
                    {"range": [200, 1000], "color": "lightcoral"},
                ],
                "threshold": {"line": {"color": "red", "width": 2}, "value": 0}
            }
        ))
        fig_bal.update_layout(height=280, margin=dict(t=40, b=20))
        st.plotly_chart(fig_bal, use_container_width=True)

        daily_target_intake = tdee - target_deficit
        st.caption(
            f"Target intake for {target_deficit} kcal deficit: **{daily_target_intake:.0f} kcal**. "
            f"Current estimated balance: **{balance:+.0f} kcal**."
        )

# ==================== TAB 3: Weight Projection ====================
with tab3:
    st.subheader("90-Day Weight Projection")
    daily_target_intake = tdee - target_deficit
    st.markdown(
        f"Assuming a sustained daily deficit of **{target_deficit} kcal** "
        f"(target intake ≈ {daily_target_intake:.0f} kcal) and mild metabolic adaptation."
    )

    projection_df = project_weight_loss(
        current_weight_kg=weight_kg,
        daily_calorie_intake=daily_target_intake,
        tdee=tdee,
        days=90,
        adjust_for_metabolic_adaptation=True,
    )

    fig_proj = px.line(
        projection_df, x="date", y="weight_kg",
        title="Projected Weight Trajectory",
        labels={"weight_kg": "Weight (kg)", "date": "Date"}
    )
    fig_proj.add_hline(y=goal_weight, line_dash="dash", line_color="green",
                       annotation_text=f"Goal: {goal_weight} kg")
    fig_proj.update_layout(height=420)
    st.plotly_chart(fig_proj, use_container_width=True)

    final_weight = projection_df["weight_kg"].iloc[-1]
    total_loss = weight_kg - final_weight
    weeks_to_goal = None
    for i, w in enumerate(projection_df["weight_kg"]):
        if w <= goal_weight:
            weeks_to_goal = i / 7
            break

    s1, s2, s3 = st.columns(3)
    s1.metric("Projected weight in 90 days", f"{final_weight:.1f} kg")
    s2.metric("Estimated total loss", f"{total_loss:.1f} kg")
    if weeks_to_goal:
        s3.metric("Approx. weeks to goal", f"{weeks_to_goal:.1f}")
    else:
        s3.metric("Goal status", "Beyond 90-day window")

    st.warning(
        "Projections are simplified models. Real-world weight change is influenced by "
        "water balance, muscle mass, hormones, measurement error, and adherence. "
        "Re-evaluate every 2–4 weeks."
    )

# ==================== TAB 4: History & Trends ====================
with tab4:
    st.subheader("Historical Trends & Future Outlook")

    use_synthetic = st.checkbox("Use synthetic demonstration data (30 days)", value=True)

    if use_synthetic:
        history = generate_synthetic_history(
            days=30,
            base_steps=steps,
            base_weight=weight_kg,
            base_calories_in=calories_intake
        )
        st.success("Synthetic data generated for illustration. Replace with real CSV upload in production.")
    else:
        uploaded = st.file_uploader(
            "Upload CSV with columns: date, steps, calories_intake, calories_burned, active_minutes, sleep_hours, weight_kg",
            type=["csv"]
        )
        if uploaded:
            history = pd.read_csv(uploaded, parse_dates=["date"])
        else:
            st.info("Upload a CSV or enable synthetic data to view charts.")
            history = pd.DataFrame()

    if not history.empty:
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Daily Steps", "Weight (kg)", "Calories In vs Out", "Sleep Hours"),
            vertical_spacing=0.12
        )

        fig.add_trace(go.Scatter(x=history["date"], y=history["steps"], name="Steps", line=dict(color="#1f77b4")), row=1, col=1)
        fig.add_trace(go.Scatter(x=history["date"], y=history["weight_kg"], name="Weight", line=dict(color="#2ca02c")), row=1, col=2)
        fig.add_trace(go.Scatter(x=history["date"], y=history["calories_intake"], name="Intake", line=dict(color="#ff7f0e")), row=2, col=1)
        fig.add_trace(go.Scatter(x=history["date"], y=history["calories_burned"], name="Burned", line=dict(color="#d62728")), row=2, col=1)
        fig.add_trace(go.Scatter(x=history["date"], y=history["sleep_hours"], name="Sleep", line=dict(color="#9467bd")), row=2, col=2)

        fig.update_layout(height=550, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

        future = predict_future_health_trend(history, target_steps=9000, target_calorie_deficit=target_deficit, days_ahead=21)
        if not future.empty:
            st.markdown("#### Short-term projected weight (next 3 weeks under target deficit)")
            fig_f = px.line(future, x="date", y="projected_weight_kg", markers=True,
                            title="Illustrative Future Weight Path")
            st.plotly_chart(fig_f, use_container_width=True)

        with st.expander("Raw history data"):
            st.dataframe(history, use_container_width=True)

# ==================== TAB 5: Methodology ====================
with tab5:
    st.markdown("""
    ### Scientific & Methodological Notes

    **BMR (Basal Metabolic Rate)**  
    Calculated with the **Mifflin–St Jeor** equation, currently preferred by many 
    nutrition bodies for non-athlete adults.

    **TDEE (Total Daily Energy Expenditure)**  
    BMR multiplied by an activity factor reflecting typical lifestyle.

    **Food Log & Calorie Estimates**  
    A curated reference list of common items (sweets, carbohydrates such as spaghetti/bread/potatoes, 
    drinks per 250 ml cup, salads, cheese, meats, tuna sandwich, etc.). Values are approximate 
    averages intended for education. Real foods vary by brand, preparation, and exact portion size.
    Users can override with a custom calorie entry.

    **AI Calorie Difference Prediction**  
    A transparent energy-balance model that compares logged (or manual) intake against estimated 
    expenditure and against the user’s chosen target deficit. It classifies the day’s balance 
    (strong/mild deficit, maintenance, surplus) and gives a rough predicted daily weight change 
    using the classic ~7 700 kcal ≈ 1 kg approximation. Recommendations are rule-based.

    **Health Score**  
    A transparent, rule-based composite (0–100) rewarding sufficient steps, activity minutes, 
    sleep duration, sustainable energy balance, and conventional BMI range. Educational only.

    **Weight Projection**  
    Uses ~7 700 kcal ≈ 1 kg with a simple linear metabolic-adaptation term.

    **Limitations**
    - Food database values are averages, not laboratory measurements.
    - Manual inputs and device estimates both contain error.
    - Individual metabolic responses vary substantially.
    - Short-term scale weight is dominated by water and glycogen shifts.

    **Future Extensions**
    - OAuth integration with Fitbit / Google Fit / Apple HealthKit
    - Personalized ML models on the user’s own longitudinal data
    - Barcode or photo-based food recognition
    - Exportable weekly reports

    ---
    *This project is intended for educational and personal-tracking purposes.  
    Consult qualified healthcare professionals for medical advice.*
    """)

# Footer
st.markdown("---")
st.caption("Health Status Prediction AI · Educational project · Manual + Food-log input mode")
