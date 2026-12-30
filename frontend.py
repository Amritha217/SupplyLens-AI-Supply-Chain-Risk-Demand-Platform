import streamlit as st
import requests
import pandas as pd
from datetime import date


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="AI Supply Chain Predictor",
    page_icon="🚢",
    layout="wide"
)


# ============================================================
# Dataset configuration
# ============================================================

# Your original DataCo dataset
DATA_PATH = "data/raw/DataCoSupplyChainDataset.csv"


# ============================================================
# Load dataset
# ============================================================

@st.cache_data
def load_dataset():

    df = pd.read_csv(DATA_PATH , encoding="latin1")

    return df


try:

    df = load_dataset()

except FileNotFoundError:

    st.error(
        "Dataset file not found. "
        "Please place 'DataCoSupplyChainDataset.csv' "
        "in the same folder as streamlit_app.py."
    )

    st.stop()


# ============================================================
# Prepare dropdown values
# ============================================================

categorical_columns = [
    "Type",
    "Category Name",
    "Customer City",
    "Customer Country",
    "Customer Segment",
    "Customer State",
    "Department Name",
    "Market",
    "Order City",
    "Order Country",
    "Order Region",
    "Order State",
    "Product Name",
    "Shipping Mode"
]


# Create dictionary containing unique values
category_options = {}

for column in categorical_columns:

    category_options[column] = sorted(
        df[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


# ============================================================
# Date range from original dataset
# ============================================================

df["order_date_for_app"] = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)

min_order_date = df["order_date_for_app"].min().date()
max_order_date = df["order_date_for_app"].max().date()


# ============================================================
# Application title
# ============================================================

st.title("🚢 AI Supply Chain Predictor")

st.subheader(
    "Predictive Supply Chain Risk & Delivery Intelligence"
)

st.write(
    "Enter order information to predict whether the order "
    "has late-delivery risk."
)


# ============================================================
# Explanation
# ============================================================

st.info(
    "Prediction target: Late_delivery_risk. "
    "The model predicts whether an order is at risk of "
    "late delivery at the time the order is placed."
)


# ============================================================
# Order information
# ============================================================

st.header("Order Information")


# Creates three columns for the input fields

col1, col2, col3 = st.columns(3)


# ============================================================
# Column 1
# ============================================================

with col1:

    order_type = st.selectbox(
        "Order Type",
        category_options["Type"]
    )


    category_name = st.selectbox(
        "Category Name",
        category_options["Category Name"]
    )


    customer_city = st.selectbox(
        "Customer City",
        category_options["Customer City"]
    )


    customer_country = st.selectbox(
        "Customer Country",
        category_options["Customer Country"]
    )


    customer_segment = st.selectbox(
        "Customer Segment",
        category_options["Customer Segment"]
    )


    customer_state = st.selectbox(
        "Customer State",
        category_options["Customer State"]
    )


    department_name = st.selectbox(
        "Department Name",
        category_options["Department Name"]
    )


    market = st.selectbox(
        "Market",
        category_options["Market"]
    )


# ============================================================
# Column 2
# ============================================================

with col2:

    order_city = st.selectbox(
        "Order City",
        category_options["Order City"]
    )


    order_country = st.selectbox(
        "Order Country",
        category_options["Order Country"]
    )


    order_region = st.selectbox(
        "Order Region",
        category_options["Order Region"]
    )


    order_state = st.selectbox(
        "Order State",
        category_options["Order State"]
    )


    product_name = st.selectbox(
        "Product Name",
        category_options["Product Name"]
    )


    shipping_mode = st.selectbox(
        "Shipping Mode",
        category_options["Shipping Mode"]
    )


    order_date = st.date_input(
        "Order Date",
        value=date(2017, 6, 15),
        min_value=min_order_date,
        max_value=max_order_date
    )


# ============================================================
# Column 3
# ============================================================

with col3:

    scheduled_days = st.number_input(
        "Scheduled Shipping Days",
        min_value=0,
        max_value=10,
        value=4,
        step=1
    )


    latitude = st.number_input(
        "Latitude",
        value=34.0522,
        format="%.6f"
    )


    longitude = st.number_input(
        "Longitude",
        value=-118.2437,
        format="%.6f"
    )


    discount = st.number_input(
        "Order Item Discount",
        min_value=0.0,
        value=20.0,
        step=1.0
    )


    discount_rate = st.number_input(
        "Order Item Discount Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.01,
        format="%.2f"
    )


    profit_ratio = st.number_input(
        "Order Item Profit Ratio",
        value=0.30,
        step=0.01,
        format="%.2f"
    )


    quantity = st.number_input(
        "Order Item Quantity",
        min_value=1.0,
        value=1.0,
        step=1.0
    )


    sales = st.number_input(
        "Sales",
        min_value=0.0,
        value=100.0,
        step=1.0
    )


    order_total = st.number_input(
        "Order Item Total",
        min_value=0.0,
        value=80.0,
        step=1.0
    )


    product_price = st.number_input(
        "Product Price",
        min_value=0.0,
        value=100.0,
        step=1.0
    )


# ============================================================
# Prediction button
# ============================================================

st.divider()


if st.button(
    "🔍 Predict Late-Delivery Risk",
    use_container_width=True
):


    # ========================================================
    # Collect frontend values
    # ========================================================

    payload = {

        "Type":
            order_type,

        "Category_Name":
            category_name,

        "Customer_City":
            customer_city,

        "Customer_Country":
            customer_country,

        "Customer_Segment":
            customer_segment,

        "Customer_State":
            customer_state,

        "Department_Name":
            department_name,

        "Market":
            market,

        "Order_City":
            order_city,

        "Order_Country":
            order_country,

        "Order_Region":
            order_region,

        "Order_State":
            order_state,

        "Product_Name":
            product_name,

        "Shipping_Mode":
            shipping_mode,

        "Days_for_shipment_scheduled":
            scheduled_days,

        "Latitude":
            latitude,

        "Longitude":
            longitude,

        "Order_Item_Discount":
            discount,

        "Order_Item_Discount_Rate":
            discount_rate,

        "Order_Item_Profit_Ratio":
            profit_ratio,

        "Order_Item_Quantity":
            quantity,

        "Sales":
            sales,

        "Order_Item_Total":
            order_total,

        "Product_Price":
            product_price,

        "order_date":
            str(order_date)
    }


    # ========================================================
    # Send request to FastAPI
    # ========================================================

    try:

        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )


        # ====================================================
        # Successful prediction
        # ====================================================

        if response.status_code == 200:

            result = response.json()


            st.divider()

            st.header("Prediction Result")


            probability = result["risk_probability"]

            prediction = result["risk_prediction"]

            label = result["risk_label"]


            # =================================================
            # Display probability
            # =================================================

            col1, col2 = st.columns(2)


            with col1:

                st.metric(
                    "Late-Delivery Risk Probability",
                    f"{probability * 100:.2f}%"
                )


            # =================================================
            # Display risk classification
            # =================================================

            with col2:

                if prediction == 1:

                    st.error(
                        f"🚨 {label}"
                    )

                else:

                    st.success(
                        f"✅ {label}"
                    )


            # =================================================
            # Display threshold
            # =================================================

            st.info(
                f"Model decision threshold: "
                f"{result['threshold']:.2f}"
            )


            # =================================================
            # Explanation
            # =================================================

            if prediction == 1:

                st.warning(
                    "The model predicts that this order "
                    "has a high risk of late delivery."
                )

            else:

                st.success(
                    "The model predicts that this order "
                    "does not have a high late-delivery risk."
                )


        # ====================================================
        # API error
        # ====================================================

        else:

            st.error(
                f"API Error: {response.text}"
            )


    # ========================================================
    # FastAPI connection error
    # ========================================================

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to FastAPI. "
            "Make sure the FastAPI server is running."
        )