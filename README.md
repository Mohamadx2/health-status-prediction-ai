# Health Status Prediction AI Project

An educational Python/Streamlit application that estimates overall health status and projects weight-change trajectories from daily activity metrics (steps, calories consumed/burned, active minutes, sleep) and structured food logging.

## Key Features

- **Manual input primary mode** (smartwatch APIs can be added later)
- **Structured Food Log** by category (sweets, carbohydrates such as spaghetti/bread/potatoes, drinks per 250 ml cup, salads, cheese, meats, tuna sandwich, custom items, etc.)
- **AI-style Calorie Difference Prediction** comparing food intake vs estimated expenditure and target deficit, with status classification and rough weight-change outlook
- Mifflin–St Jeor BMR + activity-adjusted TDEE calculation
- Transparent composite **Health Score (0–100)** with component breakdown
- 90-day weight projection under a chosen calorie deficit (with simple metabolic adaptation)
- Interactive Plotly diagrams for energy balance, category pie charts, historical trends, and future outlook
- Synthetic 30-day history generator for immediate demonstration
- CSV upload support for real historical data

## Quick Start

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Project Structure

```
health_predictor_ai/
├── app.py              # Main Streamlit application
├── utils.py            # Core calculation & projection functions
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Core Calculations

| Component | Method |
|-----------|--------|
| BMR | Mifflin–St Jeor equation |
| TDEE | BMR × activity multiplier |
| Health Score | Weighted rule-based scoring (steps, activity, sleep, energy balance, BMI) |
| Weight projection | ~7 700 kcal ≈ 1 kg + mild linear adaptation |
| Food calories | Curated educational reference database by category |

## Limitations & Caveats

- Projections are simplified models; real weight change is noisy and multifactorial.
- Food database values are approximate averages, not laboratory measurements.
- Manual inputs introduce reporting bias.
- Not a medical device or clinical diagnostic tool.
- Always consult qualified professionals for health decisions.

## Possible Next Steps

1. Add OAuth flows for Fitbit / Google Fit / Apple HealthKit.
2. Train a lightweight personal model on the user’s own longitudinal data.
3. Incorporate resting heart rate, HRV, and sleep-stage features.
4. Export PDF reports or weekly summaries.
5. Deploy to Streamlit Community Cloud or a private server.

## License

MIT (feel free to adapt and extend).
