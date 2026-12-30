# This code file creates historical features for our Phase 1 Late Delivery Prediction model.


# 1. Import the libraries

import numpy as np
import pandas as pd


# 2. Define the function to create historical features

def add_history_features(df):

    df = df.copy()


    # 3. Convert order dates and shipping dates


    fmt = "%m/%d/%Y %H:%M"

    ordered = pd.to_datetime(df["order date (DateOrders)"], format=fmt)
    shipped = pd.to_datetime(df["shipping date (DateOrders)"], format=fmt)

    now = ordered.to_numpy()


    # 4. Prepare historical order information


    hist = df.assign(known=shipped)

    hist = hist[hist["Delivery Status"] != "Shipping canceled"]

    hist = hist.drop_duplicates("Order Id").sort_values("known")


    # 5. Define a helper function to calculate historical totals


    def totals(part, times):

        n = np.searchsorted(part["known"].to_numpy(), times, side="left")

        late = np.r_[0, part["Late_delivery_risk"].cumsum().to_numpy()]

        return n, late[n]


    # 6. Calculate the overall historical late-delivery rate

    n, late = totals(hist, now)

    overall = np.where(n > 0, late / np.maximum(n, 1), 0.5)


    # 7. Calculate historical late rates for different shipping groups

    for name, cols in {
        "mode": ["Shipping Mode"],
        "mode_region": ["Shipping Mode", "Order Region"],
        "mode_city": ["Shipping Mode", "Order City"]
    }.items():


        # 8. Create unique identifiers for each shipping group


        keys = df[cols].astype(str).apply("|".join, axis=1)


        # 9. Group historical orders by their shipping identifiers


        past = dict(tuple(hist.groupby(keys.loc[hist.index])))

        rate = overall.copy()


        # 10. Calculate historical late rates for each shipping group

        for key, pos in keys.groupby(keys).indices.items():

            if key in past:

                n, late = totals(past[key], now[pos])

                rate[pos] = (late + 20 * overall[pos]) / (n + 20)  # smooth small groups


        # 11. Add the historical late-rate feature to the dataset

       
        df[f"past_late_rate_{name}"] = rate


    # 12. Calculate the number of orders placed during the previous 24 hours


    times = np.sort(ordered[~df["Order Id"].duplicated()].to_numpy())

    df["orders_last_24h"] = (
        np.searchsorted(times, now)
        - np.searchsorted(times, now - np.timedelta64(24, "h"))
    )


    # 13. Return the updated dataset

    return df
