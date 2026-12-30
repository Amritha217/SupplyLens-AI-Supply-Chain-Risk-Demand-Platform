# This code file creates historical features for our Phase 1 Late Delivery Prediction model.
# It analyses previous orders to understand historical delivery performance.
# For example, it calculates how often orders were late based on their shipping mode, region and city.
# It also calculates how many orders were placed during the previous 24 hours.
# These historical features are added to our original dataset and can be used by the ML model to improve its predictions.
# Most importantly, the code is designed to use only historical delivery outcomes that were available when each order was placed.
# This helps prevent data leakage, where the model accidentally uses information from the future.


# 1. Import the libraries

# - numpy = Used for numerical calculations, cumulative sums and searching through dates.
# - pandas = Used to load, manipulate and process the order dataset.
# - We use both libraries to calculate historical delivery rates and create new features.

import numpy as np
import pandas as pd


# 2. Define the function to create historical features

# - def add_history_features(df) = Defines a function that takes the original order dataset as input.
# - df = The DataFrame containing information about orders, shipping modes, delivery dates and delivery status.
# - df.copy() = Creates a separate copy of the dataset so that the original DataFrame is not directly modified.
# - We use this function to calculate historical information and add it as new columns to the dataset.


def add_history_features(df):

    df = df.copy()


    # 3. Convert order dates and shipping dates

    # - fmt = Defines the date format used in the original dataset.
    # - ordered = Converts the order date column into Pandas datetime format.
    # - shipped = Converts the shipping date column into Pandas datetime format.
    # - now = Converts the order dates into a NumPy array.
    # - We need these dates because we want to know which historical delivery outcomes were available when each order was placed.
    # - For example, if an order was placed on 10 August, we should only use delivery outcomes that were known before 10 August.

    fmt = "%m/%d/%Y %H:%M"

    ordered = pd.to_datetime(df["order date (DateOrders)"], format=fmt)
    shipped = pd.to_datetime(df["shipping date (DateOrders)"], format=fmt)

    now = ordered.to_numpy()


    # 4. Prepare historical order information

    # - hist = df.assign(known=shipped) = Creates a separate historical dataset and adds a new column called known.
    # - known = Uses the shipping date as the date when the delivery outcome becomes available for historical calculations.
    # - hist = hist[hist["Delivery Status"] != "Shipping canceled"] = Removes cancelled orders because they are not included in the historical delivery calculations.
    # - drop_duplicates("Order Id") = Keeps only one row for each order ID.
    # - We do this because one order can contain multiple products, and we don't want to count the same order multiple times.
    # - sort_values("known") = Sorts the historical orders according to when their delivery outcomes become available.
    # - This prepares the historical data so that we can calculate late-delivery rates without using future outcomes.

    hist = df.assign(known=shipped)

    hist = hist[hist["Delivery Status"] != "Shipping canceled"]

    hist = hist.drop_duplicates("Order Id").sort_values("known")


    # 5. Define a helper function to calculate historical totals

    # - def totals(part, times) = Defines a smaller helper function used inside add_history_features().
    # - part = Contains the historical orders we want to analyse.
    # - times = Contains the order dates for which we want to calculate historical information.
    # - n = Calculates how many historical shipping dates occurred before each given order date.
    # - np.searchsorted() = Efficiently finds the position where each order date would fit in the sorted historical shipping dates.
    # - side="left" = Ensures that outcomes with a shipping date exactly equal to the order date are excluded.
    # - late = Calculates the cumulative number of late orders.
    # - cumsum() = Adds the late-delivery values together progressively.
    # - np.r_[0, ...] = Adds an initial zero to the cumulative late-order counts.
    # - late[n] = Retrieves the number of late orders that were already known at each specified order date.
    # - return n, late[n] = Returns two values: the number of historical orders and the number of late historical orders.
    # - We use this helper function repeatedly when calculating historical late rates for different shipping groups.

    def totals(part, times):

        n = np.searchsorted(part["known"].to_numpy(), times, side="left")

        late = np.r_[0, part["Late_delivery_risk"].cumsum().to_numpy()]

        return n, late[n]


    # 6. Calculate the overall historical late-delivery rate

    # - n, late = totals(hist, now) = Calls the helper function to calculate how many historical orders and late orders were known at each order date.
    # - n = Stores the number of historical orders whose outcomes were already available.
    # - late = Stores the number of those historical orders that were late.
    # - overall = Calculates the overall historical late-delivery rate for each order.
    # - late / np.maximum(n, 1) = Divides the number of late orders by the number of known orders.
    # - np.maximum(n, 1) = Prevents division by zero when there are no previous historical orders.
    # - np.where(n > 0, ...) = Uses the calculated rate when previous historical orders exist.
    # - 0.5 = Uses 50% as a default late rate when no historical delivery outcomes are available.
    # - This overall rate will also be used when calculating the rates for individual shipping groups.

    n, late = totals(hist, now)

    overall = np.where(n > 0, late / np.maximum(n, 1), 0.5)


    # 7. Calculate historical late rates for different shipping groups

    # - The for loop calculates historical late rates using three different combinations of columns.
    # - mode = Calculates the historical late rate based only on Shipping Mode.
    # - mode_region = Calculates the historical late rate based on Shipping Mode and Order Region together.
    # - mode_city = Calculates the historical late rate based on Shipping Mode and Order City together.
    # - For example, we can calculate how often Standard Class orders were late in general.
    # - We can also calculate how often Standard Class orders going to Western Europe were late.
    # - These different groupings provide the ML model with more information about historical delivery performance.

    for name, cols in {
        "mode": ["Shipping Mode"],
        "mode_region": ["Shipping Mode", "Order Region"],
        "mode_city": ["Shipping Mode", "Order City"]
    }.items():


        # 8. Create unique identifiers for each shipping group

        # - keys = Selects the columns required for the current grouping.
        # - astype(str) = Converts the selected column values into strings.
        # - apply("|".join, axis=1) = Combines the selected values into one string for each row.
        # - "|" = Separates the values so we can identify each combination.
        # - For example, a key could be "Standard Class|Western Europe".
        # - Each key identifies a particular shipping group so that we can calculate its historical late rate.

        keys = df[cols].astype(str).apply("|".join, axis=1)


        # 9. Group historical orders by their shipping identifiers

        # - hist.groupby(keys.loc[hist.index]) = Groups the historical orders according to their shipping identifiers.
        # - keys.loc[hist.index] = Selects the group identifiers belonging to the historical rows.
        # - dict(tuple(...)) = Converts the grouped data into a dictionary.
        # - past = Stores the historical orders for each shipping group.
        # - This allows us to retrieve historical records for a particular shipping mode, region or city when calculating its late rate.

        past = dict(tuple(hist.groupby(keys.loc[hist.index])))

        rate = overall.copy()


        # 10. Calculate historical late rates for each shipping group

        # - rate = overall.copy() = Creates a copy of the overall historical late rates.
        # - We use the overall rate as the starting value for each shipping group.
        # - keys.groupby(keys).indices = Identifies the row positions belonging to each unique shipping group.
        # - key = Represents the current shipping group.
        # - pos = Contains the row positions of orders belonging to that group.
        # - if key in past = Checks whether historical records exist for the current shipping group.
        # - totals(past[key], now[pos]) = Calculates the number of previously known orders and late orders for that specific group.
        # - n = Number of historical orders in that group whose outcomes were already known.
        # - late = Number of late orders in that group.
        # - The formula below calculates a smoothed historical late rate.
        # - late + 20 * overall[pos] = Combines the group's late-order count with the overall historical late rate.
        # - n + 20 = Adjusts the denominator using a smoothing weight of 20.
        # - Smoothing is useful when a group has very few historical orders because a small sample can produce an unreliable late rate.
        # - For example, if a city has only one previous order and it was late, its raw late rate would be 100%.
        # - Smoothing pulls that rate towards the overall historical late rate instead of treating 100% as a reliable estimate.
        # - rate[pos] = Stores the smoothed historical late rate for the current group.

        for key, pos in keys.groupby(keys).indices.items():

            if key in past:

                n, late = totals(past[key], now[pos])

                rate[pos] = (late + 20 * overall[pos]) / (n + 20)  # smooth small groups


        # 11. Add the historical late-rate feature to the dataset

        # - df[f"past_late_rate_{name}"] = Creates a new column in the dataset.
        # - name = Identifies which grouping is being used: mode, mode_region or mode_city.
        # - rate = Contains the historical late rates calculated for each order.
        # - The loop creates three new columns:
        #   1. past_late_rate_mode
        #   2. past_late_rate_mode_region
        #   3. past_late_rate_mode_city
        # - These columns provide additional historical information that can be used by the Phase 1 ML model.

        df[f"past_late_rate_{name}"] = rate


    # 12. Calculate the number of orders placed during the previous 24 hours

    # - times = np.sort(...) = Creates a sorted array of order dates.
    # - ordered[...] = Selects the order dates from the dataset.
    # - df["Order Id"].duplicated() = Identifies repeated order IDs.
    # - ~ = Reverses the Boolean values so that we keep the first occurrence of each order ID.
    # - This ensures that each order is counted only once, even if it contains multiple products.
    # - np.sort() = Sorts the unique order dates chronologically.
    # - np.searchsorted(times, now) = Counts the order timestamps before each current order date.
    # - now - np.timedelta64(24, "h") = Calculates the timestamp exactly 24 hours before each order date.
    # - The second np.searchsorted() counts the timestamps before that earlier date.
    # - Subtracting these two counts gives the number of orders placed during the previous 24 hours.
    # - df["orders_last_24h"] = Adds the calculated number of orders as a new feature.
    # - This feature can help the model understand recent order activity and periods of high order volume.

    times = np.sort(ordered[~df["Order Id"].duplicated()].to_numpy())

    df["orders_last_24h"] = (
        np.searchsorted(times, now)
        - np.searchsorted(times, now - np.timedelta64(24, "h"))
    )


    # 13. Return the updated dataset

    # - return df = Returns the dataset after adding all the historical features.
    # - The original order information is preserved, and four new columns are added.
    # - These features can now be used as additional inputs when training the Phase 1 Late Delivery Prediction model.

    return df