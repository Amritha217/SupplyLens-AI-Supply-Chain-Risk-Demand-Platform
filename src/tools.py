# This turns Phase 1 and Phase 2 to functions so we can use this in agent's tools in LangGraph



# 1. Import libraries


from pathlib import Path
import joblib
import pandas as pd
from features import add_history_features



# 2. Set project root and reference date


ROOT = Path(__file__).resolve().parents[1]
AS_OF = pd.Timestamp("2017-09-01")   # the agent's "today"



# 3. Load trained models and saved parameters


pipeline = joblib.load(ROOT / "models/delay_pipeline.joblib")
threshold = joblib.load(ROOT / "models/threshold.joblib")
window = joblib.load(ROOT / "models/forecast_window.joblib")



# 4. Load and prepare the order dataset


orders = pd.read_csv(ROOT / "data/raw/DataCoSupplyChainDataset.csv", encoding="latin1")
d = pd.to_datetime(orders["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
orders = orders.assign(
    order_date=d, order_year=d.dt.year, order_month=d.dt.month, order_day=d.dt.day,
    order_day_of_week=d.dt.dayofweek, order_week=d.dt.isocalendar().week.astype(int))
orders = orders[orders["order_date"] < AS_OF]




# 5. Load and prepare the weekly demand dataset


weekly = pd.read_csv(
    ROOT / "notebooks/data/processed/weekly_demand.csv",
    parse_dates=["Date"]
)
weekly = weekly[weekly["Date"] < AS_OF]





# 6. Phase 1 Tool: Predict late-delivery risk


def predict_delay_risk(order_id: int) -> dict:
    rows = orders[orders["Order Id"] == order_id]
    if rows.empty:
        return {"error": "Order not found"}
    cols = pipeline.named_steps["prep"].feature_names_in_
    risk = float(pipeline.predict_proba(rows[cols])[:, 1].max())
    return {"order_id": order_id, "risk": round(risk, 3),
            "is_risky": bool(risk >= threshold),
            "products": rows["Product Name"].unique().tolist()}



# 7. Phase 2 Tool: Forecast product demand



def forecast_demand(product_name: str) -> dict:
    s = weekly[weekly["Product Name"] == product_name].sort_values("Date")
    if s.empty:
        return {"error": "Product not found"}
    return {"product": product_name,
            "next_week_units": round(float(s["Daily Demand"].tail(window).mean()), 1)}




# 8. Testing the functions

if __name__ == "__main__":
    print(predict_delay_risk(65618))
    print(forecast_demand("Perfect Fitness Perfect Rip Deck"))
