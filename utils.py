"""
Utility functions for Health Status Prediction AI Project.
Includes BMR/TDEE calculations, weight loss projections, and health scoring.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def mifflin_st_jeor_bmr(weight_kg: float, height_cm: float, age: int, gender: str) -> float:
    """
    Calculate Basal Metabolic Rate using the Mifflin-St Jeor equation.
    Recommended by the Academy of Nutrition and Dietetics.
    
    Men:   BMR = 10*weight + 6.25*height - 5*age + 5
    Women: BMR = 10*weight + 6.25*height - 5*age - 161
    """
    if gender.lower() in ["male", "m"]:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    return max(bmr, 1000)  # safety floor


def calculate_tdee(bmr: float, activity_level: str) -> float:
    """
    Calculate Total Daily Energy Expenditure.
    Activity multipliers based on standard guidelines.
    """
    multipliers = {
        "sedentary": 1.2,          # little or no exercise
        "lightly_active": 1.375,   # light exercise 1-3 days/week
        "moderately_active": 1.55, # moderate exercise 3-5 days/week
        "very_active": 1.725,      # hard exercise 6-7 days/week
        "extra_active": 1.9,       # very hard exercise / physical job
    }
    return bmr * multipliers.get(activity_level, 1.55)


def estimate_steps_calories(steps: int, weight_kg: float) -> float:
    """
    Rough estimate of calories burned from steps.
    Common approximation: ~0.04-0.05 kcal per step per kg, adjusted.
    More accurate: ~0.0005 * weight_kg * steps (varies by speed).
    """
    # Approximate: 0.04 kcal per step for average adult, scaled by weight
    base = 0.04 * (weight_kg / 70.0)
    return steps * base


def project_weight_loss(
    current_weight_kg: float,
    daily_calorie_intake: float,
    tdee: float,
    days: int = 90,
    adjust_for_metabolic_adaptation: bool = True
) -> pd.DataFrame:
    """
    Project weight over time given a calorie deficit.
    Uses ~7700 kcal ≈ 1 kg body fat (common approximation).
    Optionally applies simple metabolic adaptation (TDEE decreases as weight drops).
    """
    dates = [datetime.now().date() + timedelta(days=i) for i in range(days + 1)]
    weights = [current_weight_kg]
    deficits = []
    
    weight = current_weight_kg
    current_tdee = tdee
    
    for i in range(days):
        deficit = current_tdee - daily_calorie_intake
        deficits.append(deficit)
        
        # Weight change: positive deficit = loss
        # 7700 kcal ≈ 1 kg
        delta_kg = deficit / 7700.0
        weight = max(weight - delta_kg, 30.0)  # safety floor
        weights.append(weight)
        
        if adjust_for_metabolic_adaptation:
            # Simple linear adaptation: TDEE drops ~10-15 kcal per kg lost
            kg_lost = current_weight_kg - weight
            current_tdee = tdee - (kg_lost * 12)
    
    df = pd.DataFrame({
        "date": dates,
        "weight_kg": weights,
        "daily_deficit_kcal": [0] + deficits
    })
    return df


def compute_health_score(
    steps: int,
    calories_burned: float,
    calories_intake: float,
    sleep_hours: float,
    active_minutes: int,
    weight_kg: float,
    height_cm: float,
    age: int,
    gender: str
) -> dict:
    """
    Compute a composite Health Score (0-100) based on multiple lifestyle factors.
    Components are weighted according to public health guidelines (WHO, AHA, etc.).
    
    Scoring logic (approximate):
    - Steps: 10k steps/day ideal (WHO recommends 7-10k+)
    - Calorie balance: mild deficit or maintenance preferred for health
    - Sleep: 7-9 hours ideal
    - Active minutes: 150+ moderate or 75 vigorous per week (~30+ daily)
    - BMI contribution
    """
    scores = {}
    
    # 1. Steps score (max 25 points)
    if steps >= 10000:
        scores["steps"] = 25
    elif steps >= 7500:
        scores["steps"] = 20
    elif steps >= 5000:
        scores["steps"] = 15
    elif steps >= 3000:
        scores["steps"] = 10
    else:
        scores["steps"] = max(0, steps / 300)
    
    # 2. Activity minutes score (max 20 points)
    if active_minutes >= 45:
        scores["activity"] = 20
    elif active_minutes >= 30:
        scores["activity"] = 16
    elif active_minutes >= 20:
        scores["activity"] = 12
    else:
        scores["activity"] = max(0, active_minutes * 0.4)
    
    # 3. Sleep score (max 20 points)
    if 7 <= sleep_hours <= 9:
        scores["sleep"] = 20
    elif 6 <= sleep_hours < 7 or 9 < sleep_hours <= 10:
        scores["sleep"] = 14
    elif 5 <= sleep_hours < 6:
        scores["sleep"] = 8
    else:
        scores["sleep"] = 4
    
    # 4. Calorie balance score (max 20 points)
    # Mild deficit (-200 to -500) or slight surplus for building is healthy
    balance = calories_intake - calories_burned
    if -500 <= balance <= 200:
        scores["calories"] = 20
    elif -800 <= balance < -500 or 200 < balance <= 400:
        scores["calories"] = 14
    elif balance < -800:
        scores["calories"] = 8  # aggressive deficit
    else:
        scores["calories"] = 6  # large surplus
    
    # 5. BMI score (max 15 points)
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2) if height_m > 0 else 25
    if 18.5 <= bmi < 25:
        scores["bmi"] = 15
    elif 25 <= bmi < 27 or 17 <= bmi < 18.5:
        scores["bmi"] = 11
    elif 27 <= bmi < 30 or 16 <= bmi < 17:
        scores["bmi"] = 7
    else:
        scores["bmi"] = 3
    
    total = sum(scores.values())
    
    # Interpretation
    if total >= 85:
        status = "Excellent"
        color = "green"
    elif total >= 70:
        status = "Good"
        color = "blue"
    elif total >= 55:
        status = "Fair"
        color = "orange"
    else:
        status = "Needs Improvement"
        color = "red"
    
    return {
        "total_score": round(total, 1),
        "component_scores": scores,
        "status": status,
        "color": color,
        "bmi": round(bmi, 1),
        "interpretation": _get_interpretation(total, scores)
    }


def _get_interpretation(total: float, scores: dict) -> str:
    tips = []
    if scores.get("steps", 0) < 15:
        tips.append("Increase daily steps toward 8,000–10,000.")
    if scores.get("activity", 0) < 12:
        tips.append("Add more moderate-to-vigorous activity minutes.")
    if scores.get("sleep", 0) < 14:
        tips.append("Prioritize 7–9 hours of consistent sleep.")
    if scores.get("calories", 0) < 14:
        tips.append("Review calorie balance for sustainability.")
    if scores.get("bmi", 0) < 11:
        tips.append("Consider gradual progress toward a healthier BMI range.")
    
    if not tips:
        return "Your current lifestyle metrics support strong overall health. Maintain consistency."
    return " ".join(tips)


def generate_synthetic_history(
    days: int = 30,
    base_steps: int = 7500,
    base_weight: float = 75.0,
    base_calories_in: float = 2200,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate realistic synthetic daily health data for demonstration and charts.
    """
    np.random.seed(seed)
    dates = [datetime.now().date() - timedelta(days=days - i) for i in range(days)]
    
    steps = np.clip(np.random.normal(base_steps, 1800, days), 2000, 16000).astype(int)
    calories_in = np.clip(np.random.normal(base_calories_in, 300, days), 1400, 3500)
    active_min = np.clip(np.random.normal(35, 15, days), 5, 90).astype(int)
    sleep = np.clip(np.random.normal(7.2, 1.0, days), 4.5, 10.0)
    
    # Simple weight trend with noise
    weight_trend = np.linspace(0, -1.2, days)  # slight loss trend
    weights = base_weight + weight_trend + np.random.normal(0, 0.25, days)
    
    # Approximate calories burned
    calories_out = 1800 + (steps * 0.04) + (active_min * 6) + np.random.normal(0, 80, days)
    
    df = pd.DataFrame({
        "date": dates,
        "steps": steps,
        "calories_intake": calories_in.round(0),
        "calories_burned": calories_out.round(0),
        "active_minutes": active_min,
        "sleep_hours": sleep.round(1),
        "weight_kg": weights.round(2)
    })
    return df


def predict_future_health_trend(
    history_df: pd.DataFrame,
    target_steps: int = 9000,
    target_calorie_deficit: float = 400,
    days_ahead: int = 30
) -> pd.DataFrame:
    """
    Simple linear trend + target-based projection for future metrics.
    Not a deep ML model, but useful for illustrative predictions.
    """
    if history_df.empty or len(history_df) < 5:
        return pd.DataFrame()
    
    last_date = history_df["date"].max()
    last_weight = history_df["weight_kg"].iloc[-1]
    
    future_dates = [last_date + timedelta(days=i+1) for i in range(days_ahead)]
    
    # Assume gradual improvement toward targets
    projected_weights = []
    weight = last_weight
    for i in range(days_ahead):
        # Approx 400 kcal deficit → ~0.052 kg/day
        weight -= (target_calorie_deficit / 7700.0)
        projected_weights.append(round(weight, 2))
    
    return pd.DataFrame({
        "date": future_dates,
        "projected_weight_kg": projected_weights,
        "target_steps": [target_steps] * days_ahead
    })


# ---------------------------------------------------------------------------
# Food calorie reference database (approximate average values)
# Values are educational estimates; real products vary by brand, portion, preparation.
# ---------------------------------------------------------------------------
FOOD_DATABASE = {
    # Category: list of (name, kcal_per_unit, unit_description)
    "Sweets": [
        ("Chocolate bar (standard)", 250, "1 bar (~50g)"),
        ("Cookie / biscuit", 50, "1 piece"),
        ("Cake slice", 350, "1 slice"),
        ("Ice cream scoop", 140, "1 scoop"),
        ("Candy / sweets portion", 120, "small handful"),
    ],
    "Carbohydrates": [
        ("Spaghetti / pasta (cooked)", 220, "1 plate / 200g"),
        ("White bread slice", 80, "1 slice"),
        ("Whole-grain bread slice", 70, "1 slice"),
        ("Potato (boiled/baked, medium)", 160, "1 medium"),
        ("French fries portion", 350, "medium portion"),
        ("Rice (cooked)", 200, "1 cup / 150g"),
        ("Cereal with milk", 250, "1 bowl"),
    ],
    "Drinks (250 ml cup)": [
        ("Coffee (black)", 5, "250 ml"),
        ("Coffee with milk / latte", 80, "250 ml"),
        ("Tea (plain)", 2, "250 ml"),
        ("Cola / soft drink", 105, "250 ml"),
        ("Fruit juice", 110, "250 ml"),
        ("Beer", 110, "250 ml"),
        ("Wine", 170, "250 ml glass"),
        ("Water / sparkling water", 0, "250 ml"),
    ],
    "Salads & Vegetables": [
        ("Green salad (no dressing)", 40, "1 portion"),
        ("Salad with light dressing", 90, "1 portion"),
        ("Salad with rich dressing / cheese", 180, "1 portion"),
        ("Vegetable side", 50, "1 portion"),
    ],
    "Dairy & Cheese": [
        ("Cheese slice / portion", 110, "1 slice (~30g)"),
        ("Cheese plate", 250, "small plate"),
        ("Yogurt (plain)", 100, "1 cup"),
        ("Yogurt (sweetened / fruit)", 150, "1 cup"),
        ("Milk (250 ml)", 120, "250 ml"),
    ],
    "Proteins / Meat": [
        ("Chicken breast (grilled)", 165, "100g"),
        ("Beef steak / portion", 250, "100-120g"),
        ("Pork / ham portion", 200, "100g"),
        ("Fish (white, baked)", 120, "100g"),
        ("Tuna (canned in water)", 100, "1 can drained"),
        ("Eggs (2 large)", 140, "2 eggs"),
        ("Tofu portion", 120, "100g"),
    ],
    "Sandwiches & Prepared": [
        ("Tuna sandwich", 350, "1 sandwich"),
        ("Ham & cheese sandwich", 380, "1 sandwich"),
        ("Chicken sandwich", 400, "1 sandwich"),
        ("Burger (standard)", 500, "1 burger"),
        ("Pizza slice", 280, "1 slice"),
    ],
    "Other / Custom": [
        ("Custom item (enter kcal below)", 0, "user-defined"),
    ],
}


def get_all_food_items() -> list:
    """Flatten database into list of dicts for UI selection."""
    items = []
    for category, foods in FOOD_DATABASE.items():
        for name, kcal, unit in foods:
            items.append({
                "category": category,
                "name": name,
                "kcal_per_unit": kcal,
                "unit": unit,
                "label": f"{name} ({unit}) — ~{kcal} kcal"
            })
    return items


def calculate_food_calories(selected_items: list[dict]) -> dict:
    """
    Calculate total calories and breakdown from a list of selected food items.
    Each item: {"name": str, "kcal_per_unit": float, "quantity": float, "category": str}
    """
    if not selected_items:
        return {
            "total_kcal": 0.0,
            "by_category": {},
            "items": [],
            "item_count": 0
        }
    
    total = 0.0
    by_cat = {}
    details = []
    
    for item in selected_items:
        qty = float(item.get("quantity", 1))
        kcal = float(item.get("kcal_per_unit", 0)) * qty
        cat = item.get("category", "Other")
        total += kcal
        by_cat[cat] = by_cat.get(cat, 0) + kcal
        details.append({
            "name": item.get("name", "Unknown"),
            "category": cat,
            "quantity": qty,
            "kcal": round(kcal, 1)
        })
    
    return {
        "total_kcal": round(total, 1),
        "by_category": {k: round(v, 1) for k, v in by_cat.items()},
        "items": details,
        "item_count": len(details)
    }


def predict_calorie_difference(
    food_total: float,
    estimated_burned: float,
    tdee: float,
    target_deficit: float = 400
) -> dict:
    """
    AI-style analysis of calorie difference between intake (from foods) and expenditure.
    Returns structured insights and predicted impact.
    """
    balance = food_total - estimated_burned
    vs_tdee = food_total - tdee
    vs_target = food_total - (tdee - target_deficit)
    
    # Predicted daily weight impact (very approximate)
    daily_kg_change = -balance / 7700.0   # negative balance = loss
    
    if balance < -400:
        status = "Strong deficit"
        outlook = "Likely weight loss if sustained; monitor energy and recovery."
        color = "green"
    elif -400 <= balance < -100:
        status = "Mild deficit"
        outlook = "Sustainable fat-loss range for most people."
        color = "lightgreen"
    elif -100 <= balance <= 150:
        status = "Near maintenance"
        outlook = "Weight stability expected; good for recomposition or maintenance phases."
        color = "blue"
    elif 150 < balance <= 400:
        status = "Mild surplus"
        outlook = "Possible slow weight gain; useful for muscle building if protein and training are adequate."
        color = "orange"
    else:
        status = "Large surplus"
        outlook = "Higher risk of fat gain if continued; consider adjusting portions or activity."
        color = "red"
    
    # Simple recommendations
    recommendations = []
    if food_total > tdee + 300:
        recommendations.append("Consider reducing high-calorie items (sweets, large pasta portions, sugary drinks) or increasing activity.")
    if balance > 200 and estimated_burned < tdee * 0.9:
        recommendations.append("Activity appears relatively low compared with intake; a walk or extra active minutes would help close the gap.")
    if not recommendations:
        recommendations.append("Current balance looks reasonable relative to estimated expenditure. Consistency matters more than single-day perfection.")
    
    return {
        "balance_kcal": round(balance, 1),
        "vs_tdee_kcal": round(vs_tdee, 1),
        "vs_target_kcal": round(vs_target, 1),
        "predicted_daily_kg_change": round(daily_kg_change, 3),
        "status": status,
        "outlook": outlook,
        "color": color,
        "recommendations": recommendations
    }
