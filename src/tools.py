# This turns Phase 1 and Phase 2 to functions so we can use this in agent's tools in LangGraph



# 1. Import libraries

# - from pathlib import Path = Imports Path to work with file and folder paths.
# - import joblib = Imports Joblib to load the trained ML models and saved parameters.
# - import pandas as pd = Imports Pandas to load, process and filter the datasets.



from pathlib import Path
import joblib
import pandas as pd
from features import add_history_features



# 2. Set project root and reference date

# - ROOT = Path(__file__).resolve().parents[1] = Finds the main project directory.
# - __file__ = Refers to the current Python file (tools.py).
# - resolve() = Converts the file path into an absolute path.
# - parents[1] = Moves one directory above the src folder to the project root.
# - AS_OF = pd.Timestamp("2017-09-01") = Sets the reference date for our historical simulation.
# - AS_OF as a cut-off date that tells your AI agent what date it should pretend is today. This tells the agent "Pretend today is 1 September 2017. Only use historical data from before this date."
# - We set AS_OF to prevent data leakage. Our dataset contains orders from January 20215 to January 2018. We use the information before September 2017. This prevents data leakage by not using data from October 2017 to January 2018. We use the past data (from January 2015 to Aug 2017) to make predicitons



ROOT = Path(__file__).resolve().parents[1]
AS_OF = pd.Timestamp("2017-09-01")   # the agent's "today"



# 3. Load trained models and saved parameters

# - pipeline = joblib.load(...) = Loads the trained Phase 1 late-delivery prediction pipeline.
# - delay_pipeline.joblib = Contains the preprocessing steps and trained classification model.
# - threshold = joblib.load(...) = Loads the classification threshold selected during Phase 1 model evaluation.
# - The threshold is used to decide whether an order is classified as risky.
# - window = joblib.load(...) = Loads the selected forecasting window from Phase 2.
# - The window determines how many recent weekly demand observations are used to calculate the forecast.



pipeline = joblib.load(ROOT / "models/delay_pipeline.joblib")
threshold = joblib.load(ROOT / "models/threshold.joblib")
window = joblib.load(ROOT / "models/forecast_window.joblib")



# 4. Load and prepare the order dataset

# - orders = pd.read_csv(...) = Loads the original DataCo supply chain dataset.
# - encoding="latin1" = Uses Latin-1 encoding to avoid character encoding errors when reading the dataset.
# - d = pd.to_datetime(...) = Converts the order date column from text into Pandas datetime format.
# - format="%m/%d/%Y %H:%M" = Specifies the date format in the original dataset.
# - orders.assign(...) = Creates additional date-related columns needed by the Phase 1 ML pipeline.
# - order_date = Stores the converted order date.
# - order_year = Extracts the year from the order date.
# - order_month = Extracts the month from the order date.
# - order_day = Extracts the day of the month.
# - order_day_of_week = Extracts the weekday as a number (Monday = 0, Sunday = 6).
# - order_week = Extracts the ISO calendar week number.
# - orders = orders[orders["order_date"] < AS_OF] = Keeps only orders placed before the reference date.
# - This prevents the agent from using orders dated on or after its simulated "today".


orders = pd.read_csv(ROOT / "data/raw/DataCoSupplyChainDataset.csv", encoding="latin1")
d = pd.to_datetime(orders["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
orders = orders.assign(
    order_date=d, order_year=d.dt.year, order_month=d.dt.month, order_day=d.dt.day,
    order_day_of_week=d.dt.dayofweek, order_week=d.dt.isocalendar().week.astype(int))
orders = orders[orders["order_date"] < AS_OF]




# 5. Load and prepare the weekly demand dataset

# - weekly = pd.read_csv(...) = Loads the processed weekly demand dataset created in Phase 2.
# - ROOT / "notebooks/data/processed/weekly_demand.csv" = Specifies the location of the weekly demand CSV file.
# - parse_dates=["Date"] = Automatically converts the Date column into Pandas datetime format.
# - weekly = weekly[weekly["Date"] < AS_OF] = Keeps only weekly records dated before the reference date.
# - This ensures that the demand forecasting function uses historical data available before the simulated "today".


weekly = pd.read_csv(
    ROOT / "notebooks/data/processed/weekly_demand.csv",
    parse_dates=["Date"]
)
weekly = weekly[weekly["Date"] < AS_OF]





# 6. Phase 1 Tool: Predict late-delivery risk

# - def predict_delay_risk(order_id: int) -> dict = Defines a function that predicts the late-delivery risk for a given order ID.
# - order_id: int = Expects the order ID as an integer.
# - -> dict = Indicates that the function returns a Python dictionary.
# - rows = orders[orders["Order Id"] == order_id] = Finds all dataset rows belonging to the specified order.
# - if rows.empty = Checks whether the order ID exists in the filtered dataset.
# - return {"error": "Order not found"} = Returns an error message if no matching order is found.
# - cols = pipeline.named_steps["prep"].feature_names_in_ = Retrieves the feature names expected by the pipeline's preprocessing step.
# - pipeline.named_steps["prep"] = Accesses the preprocessing step inside the trained pipeline.
# - feature_names_in_ = Contains the names of the input columns used during model training.
# - pipeline.predict_proba(rows[cols]) = Uses the trained pipeline to calculate the probability of each class.
# - rows[cols] = Selects only the required input features in the correct order.
# - [:, 1] = Extracts the probability of class 1, which represents the late-delivery class in this setup.
# - .max() = Selects the highest predicted risk across all item rows belonging to the order.
# - float() = Converts the prediction into a standard Python float.
# - risk = Stores the predicted late-delivery probability.
# - round(risk, 3) = Rounds the risk probability to three decimal places.
# - is_risky = Checks whether the predicted risk is greater than or equal to the selected threshold.
# - bool() = Converts the threshold comparison into True or False.
# - products = Returns the unique product names associated with the order.
# - .unique().tolist() = Removes duplicate product names and converts the result into a Python list.
# - return = Returns the order ID, predicted risk, risk classification and products.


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

# - def forecast_demand(product_name: str) -> dict = Defines a function that forecasts next week's demand for a product.
# - product_name: str = Expects the product name as a string.
# - s = weekly[weekly["Product Name"] == product_name] = Filters the weekly demand dataset for the requested product.
# - .sort_values("Date") = Sorts the product's weekly demand records chronologically.
# - if s.empty = Checks whether the requested product exists in the weekly demand dataset.
# - return {"error": "Product not found"} = Returns an error message if no matching product is found.
# - s["Daily Demand"] = Selects the demand column. Although it is named Daily Demand, its values represent weekly totals in this dataset.
# - .tail(window) = Selects the most recent number of weekly observations specified by the saved forecasting window.
# - .mean() = Calculates the average demand across those selected weeks.
# - float() = Converts the forecast into a standard Python float.
# - round(..., 1) = Rounds the predicted demand to one decimal place.
# - return = Returns the product name and its predicted next-week demand in units.




def forecast_demand(product_name: str) -> dict:
    s = weekly[weekly["Product Name"] == product_name].sort_values("Date")
    if s.empty:
        return {"error": "Product not found"}
    return {"product": product_name,
            "next_week_units": round(float(s["Daily Demand"].tail(window).mean()), 1)}




# 8. Testing the functions

# - if __name__ == "__main__" = Ensures that the following code runs only when this file is executed directly.
# - print(predict_delay_risk(65618)) = Calls the Phase 1 function using order ID 65618 and prints its prediction.
# - print(forecast_demand("Perfect Fitness Perfect Rip Deck")) = Calls the Phase 2 function using the specified product name and prints its demand forecast.
# - These two statements help us test whether both functions work correctly before connecting them to the agent.



if __name__ == "__main__":
    print(predict_delay_risk(65618))
    print(forecast_demand("Perfect Fitness Perfect Rip Deck"))