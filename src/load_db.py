# This file is used to load the SupplyLens AI order data into a PostgreSQL database and prepare it for the AI agent to access safely.



# 1. Import libraries and required project data

# - os = Allows us to access environment variables stored in the system.
# - pandas = Used to select, organise, clean and prepare the order data.
# - load_dotenv = Loads database connection settings from the .env file.
# - create_engine = Creates a connection between Python and PostgreSQL.
# - text = Allows us to execute SQL statements through SQLAlchemy.
# - orders = Imports the order dataset prepared in tools.py.
# - AS_OF = Imports the agent's simulated reference date.
# - ROOT = Provides the root directory of the SupplyLens AI project.
# - We need these libraries and variables to prepare the order data
#   and transfer it into our PostgreSQL database.



import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from tools import orders, AS_OF, ROOT



# 2. Load environment variables and connect to PostgreSQL

# - load_dotenv(ROOT / ".env") = Loads the environment variables
#   stored in the project's .env file.
# - DB_ADMIN_URL = Contains the PostgreSQL administrator connection URL.
# - os.environ["DB_ADMIN_URL"] = Retrieves the database connection URL.
# - create_engine() = Creates a SQLAlchemy database engine using
#   the connection URL.
# - engine = Stores the database engine that we will use to upload
#   data and execute SQL commands.
# - We need this connection so that Python can communicate with
#   our PostgreSQL database.

load_dotenv(ROOT / ".env")

engine = create_engine(os.environ["DB_ADMIN_URL"])


# 3. Select and rename the required order columns

# - cols = Defines the original dataset columns and their new names.
# - Order Id = Identifies each order.
# - order_date = Records when the order was placed.
# - shipping_mode = Stores the shipping method used for the order.
# - order_region = Stores the destination region.
# - order_city = Stores the destination city.
# - product_name = Identifies the product in the order.
# - quantity = Records the quantity of the product ordered.
# - item_total = Stores the total value of the order item.
# - delivery_status = Records the delivery outcome.
# - orders[list(cols)] = Selects only the columns we need from
#   the original order dataset.
# - rename(columns=cols) = Renames the selected columns using
#   simpler and more consistent database column names.
# - table = Stores the prepared DataFrame before uploading it.
# - We do this to keep the database focused on the information
#   required by our SupplyLens AI application.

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

# - pd.to_datetime() = Converts the shipping date column into
#   Pandas datetime format.
# - shipped = Stores the shipping dates for the original orders.
# - AS_OF = Represents the simulated date on which the agent
#   is supposed to make its decisions.
# - shipped >= AS_OF = Identifies orders whose shipping dates
#   are on or after the agent's simulated reference date.
# - table.loc[...] = Selects the corresponding rows and column.
# - delivery_status = The column containing the actual delivery outcome.
# - None = Replaces the delivery status with a missing value.
# - We do this to prevent the agent from seeing future delivery outcomes
#   that would not have been available at its simulated decision time.
# - This helps reduce information leakage when the agent analyses orders.

shipped = pd.to_datetime(
    orders["shipping date (DateOrders)"],
    format="%m/%d/%Y %H:%M"
)

table.loc[shipped >= AS_OF, "delivery_status"] = None


# 5. Upload the prepared order data into PostgreSQL

# - to_sql() = Transfers the Pandas DataFrame into a database table.
# - "order_items" = Sets the name of the PostgreSQL table.
# - engine = Specifies the PostgreSQL database connection.
# - if_exists="replace" = Replaces the existing table if it already exists.
# - index=False = Prevents Pandas from adding its DataFrame index
#   as an extra database column.
# - We use this to store the prepared order information in PostgreSQL
#   so that our application can retrieve it later.

table.to_sql(
    "order_items",
    engine,
    if_exists="replace",
    index=False
)


# 6. Create a restricted database reader account

# - engine.begin() = Opens a database connection and transaction.
# - con = Represents the active database connection.
# - CREATE ROLE = Creates a new PostgreSQL database role.
# - reader LOGIN = Creates a role that can log in to PostgreSQL.
# - PASSWORD 'reader123' = Sets the password for the reader account.
# - EXCEPTION WHEN duplicate_object THEN NULL = Prevents an error
#   if the reader role already exists.
# - We create this account so that our AI agent can access the database
#   using a separate account instead of the administrator account.

with engine.begin() as con:

    con.execute(text("""DO $$ BEGIN
        CREATE ROLE reader LOGIN PASSWORD 'reader123';
        EXCEPTION WHEN duplicate_object THEN NULL; END $$"""))


    # 7. Give the reader account permission to read order data

    # - GRANT SELECT = Gives permission to retrieve and read data.
    # - order_items = Specifies the table the reader can access.
    # - TO reader = Assigns this permission to the reader account.
    # - We only grant SELECT permission because the agent needs to
    #   retrieve order information, not modify or delete it.

    con.execute(
        text("GRANT SELECT ON order_items TO reader")
    )


    # 8. Set a query execution time limit

    # - ALTER ROLE reader = Changes settings for the reader account.
    # - statement_timeout = Sets a maximum execution time for SQL queries.
    # - '5s' = Cancels a query if it runs for longer than five seconds.
    # - We use this to prevent queries from running for too long
    #   and consuming unnecessary database resources.

    con.execute(
        text("ALTER ROLE reader SET statement_timeout = '5s'")
    )


# 9. Display the number of uploaded rows

# - len(table) = Counts the number of rows in the prepared DataFrame.
# - print() = Displays the number of rows loaded into the database.
# - This helps us verify how many order-item records were uploaded.

print("Loaded rows:", len(table))
