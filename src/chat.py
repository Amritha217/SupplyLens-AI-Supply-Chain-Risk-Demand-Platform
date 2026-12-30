# This file builds a chatbot for Supply Chain using LangChain, Phase 1 and Phase 2 ML models.

# This agent is conversational. A user can ask questions, and the LLM decides which tools to call to answer them.



# 1. Import libraries


import pandas as pd
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
import tools as t
import json, os
from sqlalchemy import create_engine, text




# 2. Load API Key. Then creates a database query tool that allows your SupplyLens AI agent to retrieve information from your PostgreSQL database.


load_dotenv(t.ROOT / ".env")


engine = create_engine(os.environ["DB_READ_URL"])

@tool
def query_orders(sql: str) -> str:

    """Run one PostgreSQL SELECT on table order_items (one row per order item).
    Columns: order_id, order_date, shipping_mode, order_region, order_city,
    product_name, quantity, item_total, delivery_status (NULL = not yet known;
    late = 'Late delivery'). Use for counts, totals and lists."""


    if not sql.strip().lower().startswith("select"):
        return "Only SELECT queries are allowed"
    
    try:
        with engine.connect() as con:
            rows = con.execute(text(sql)).mappings().fetchmany(20)
        return json.dumps([dict(r) for r in rows], default=str)
    except Exception as e:
        return f"Query failed: {str(e).splitlines()[0]}"





# 3. Tool 1: Delay risk


@tool
def delay_risk(order_id: int) -> dict:
    """Predicted late-delivery risk of an order, plus the actual outcome if known."""
    result = t.predict_delay_risk(order_id)

    if "error" in result:
        return result
    
    row = t.orders[t.orders["Order Id"] == order_id].iloc[0]
    known = row["order_date"] < t.AS_OF - pd.Timedelta("7D")
    status = row["Delivery Status"]
    result["actual_outcome"] = status if known else "not yet known"

    if known and status != "Shipping canceled":
        result["prediction_correct"] = bool(result["is_risky"] == (status == "Late delivery"))

    return result




# 4. Tool 2: Demand forecasting



@tool
def demand_forecast(product_name : str) -> dict:
    """Forecast next week's units for a product"""
    return t.forecast_demand(product_name)





# 5. Tool 3: Order facts



@tool
def order_facts(order_id: int) -> dict:
    """Get an order's shipping mode and that mode's past late rate. Use for 'why' questions."""

    rows = t.orders[t.orders["Order Id"] == order_id]

    if rows.empty:
        return {"error": "Order not found"}
    
    mode = rows["Shipping Mode"].iloc[0]

    past = t.orders[
    t.orders["order_date"] < t.AS_OF - pd.Timedelta("7D")
    ]

    rate = past.loc[
    past["Shipping Mode"] == mode,
    "Late_delivery_risk"
    ].mean()

    return {
    "shipping_mode": mode,
    "past_late_rate": round(float(rate), 3),
    "scheduled_days": int(
        rows["Days for shipment (scheduled)"].iloc[0]
    )
    }



# 6. Creating the AI agent


agent = create_agent(
    ChatGroq(model="openai/gpt-oss-20b", temperature=0),
    tools=[delay_risk, demand_forecast, order_facts, query_orders],
    system_prompt=(
        "You are a supply chain assistant. Answer only from tool results. "
        "For counts, totals, rankings or lists of orders, call query_orders. "
        "Count orders with COUNT(DISTINCT order_id). "
        "Past late rates are context, not proof of why the model scored an order. "
        "For 'why' questions, always call both delay_risk and order_facts. "
        "Call the risk a prediction, never a fact. If an actual outcome is known, "
        "state it separately and quote actual_outcome word for word. "
        "You can only read data, never change it. "
        "If the tools cannot answer, say so."),
    checkpointer=InMemorySaver())


# 7. Running the chatbot


if __name__ == "__main__":

    config = {"configurable": {"thread_id": "chat"}}
    seen = 0

    while (question := input("\nAsk (or 'exit'): ")) != "exit":
        messages = agent.invoke({"messages": [("user", question)]}, config)["messages"]
        for m in messages[seen:]:
            for call in getattr(m, "tool_calls", []):
                print("  tool:", call["name"], call["args"])

        seen = len(messages)
        print(messages[-1].content)
