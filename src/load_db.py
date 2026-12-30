# This file is used to load the SupplyLens AI order data into a PostgreSQL database and prepare it for the AI agent to access safely.



# 1. Import libraries and required project data



import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from tools import orders, AS_OF, ROOT



# 2. Load environment variables and connect to PostgreSQL


load_dotenv(ROOT / ".env")

engine = create_engine(os.environ["DB_ADMIN_URL"])


# 3. Select and rename the required order columns


cols = {
    "Order Id": "order_id",
    "order_date": "order_date",
    "Shipping Mode": "shipping_mode",
    "Order Region": "order_region",
    "Order City": "order_city",
    "Product Name": "product_name",
    "Order Item Quantity": "quantity",
    "Order Item Total": "item_total",
    "Delivery Status": "delivery_status"
}

table = orders[list(cols)].rename(columns=cols)


# 4. Hide delivery outcomes that were not yet known


shipped = pd.to_datetime(
    orders["shipping date (DateOrders)"],
    format="%m/%d/%Y %H:%M"
)

table.loc[shipped >= AS_OF, "delivery_status"] = None


# 5. Upload the prepared order data into PostgreSQL


table.to_sql(
    "order_items",
    engine,
    if_exists="replace",
    index=False
)


# 6. Create a restricted database reader account


with engine.begin() as con:

    con.execute(text("""DO $$ BEGIN
        CREATE ROLE reader LOGIN PASSWORD 'reader123';
        EXCEPTION WHEN duplicate_object THEN NULL; END $$"""))


    # 7. Give the reader account permission to read order data


    con.execute(
        text("GRANT SELECT ON order_items TO reader")
    )


    # 8. Set a query execution time limit


    con.execute(
        text("ALTER ROLE reader SET statement_timeout = '5s'")
    )


# 9. Display the number of uploaded rows

print("Loaded rows:", len(table))
