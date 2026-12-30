# This file builds a chatbot for Supply Chain using LangChain, Phase 1 and Phase 2 ML models.

# This agent is conversational. A user can ask questions, and the LLM decides which tools to call to answer them.



# 1. Import libraries

# - create_agent = Creates an AI agent that can use tools.
# - tool = Converts Python functions into tools the LLM can call.
# - InMemorySaver = Stores conversation state in memory.
# - tools as t = Imports tools.py module.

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

# - Instead of loading the entire database into Python, the agent can ask the database for the information it needs using SQL.
# - os.environ["DB_READ_URL"] = retrieves the PostgreSQL connection URL stored in your environment variables.
# - create_engine() = creates the database connection engine using that URL.
# - engine = the object your Python code will use to communicate with PostgreSQL.
# - @tool = converts the Python function into a tool that a LangChain AI agent can call
# - query_orders = the name of the tool.
# - if not sql.strip().lower().startswith = This checks whether the query starts with SELECT. Removes spaces at the beginning and end. Converts the query to lowercase. .startswith("select") checks whether the query begins with the word select. not reverses the condition.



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

# - @tool = Converts the delay_risk() Python function into a tool that the LLM can call.
# - delay_risk(order_id: int) = Accepts an order ID from the user and uses the Phase 1 ML model to predict its late-delivery risk.
# - t.predict_delay_risk(order_id) = Calls the prediction function from tools.py.
# - if "error" in result = Checks whether the prediction function returned an error, such as an order not being found.
# - row = Finds the first dataset row belonging to the specified order ID.
# - known = Checks whether the order date is more than seven days before the reference date. This is our rule for deciding whether the actual outcome is available.
# - status = Extracts the actual delivery status from the dataset.
# - result["actual_outcome"] = Adds the actual delivery status to the prediction result if it is considered known. Otherwise, it stores "not yet known".
# - if known and status != "Shipping canceled" = Checks whether the actual outcome is known and the order was not cancelled.
# - result["prediction_correct"] = Compares the model's risky classification with the actual delivery outcome.
# - bool() = Converts the comparison result into True or False.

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

# - @tool = Converts the demand_forecast() Python function into a tool that the LLM can call.
# - demand_forecast(product_name: str) = Accepts the exact product name provided by the user.
# - t.forecast_demand(product_name) = Calls the Phase 2 demand forecasting function from tools.py.
# - The function returns the predicted demand for the product during the next week.
# - This allows the chatbot to answer questions about future product demand.
        

@tool
def demand_forecast(product_name : str) -> dict:
    """Forecast next week's units for a product"""
    return t.forecast_demand(product_name)





# 5. Tool 3: Order facts

# - @tool = Converts the order_facts() Python function into a tool that the LLM can call.
# - order_facts(order_id: int) = Accepts an order ID and retrieves additional information about that order.
# - rows = t.orders[t.orders["Order Id"] == order_id] => Finds all rows belonging to the specified order.
# - if rows.empty = Checks whether the order exists in the dataset. If not, it returns an error message.
# - mode = rows["Shipping Mode"].iloc[0] => Extracts the shipping mode of the order.
# - past = t.orders[...] => Selects historical records more than seven days before the reference date.
# - rate = Calculates the average Late_delivery_risk for records using the same shipping mode.
# - scheduled_days = Retrieves the scheduled shipping duration for the order.
# - return = Returns the shipping mode, historical late rate and scheduled shipping days.
# - This tool provides additional context when the user asks why an order has a particular risk.
# - The historical late rate provides context, but it does not prove the reason for an individual order's predicted risk.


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

# - create_agent() = Creates the conversational AI agent.
# - ChatGroq(model="openai/gpt-oss-20b", temperature=0) = Connects the agent to the Groq-hosted language model.
# - model = Specifies which language model we want to use.
# - temperature=0 = Makes the model's responses more consistent and less random.
# - tools = Provides the three Python functions that the LLM is allowed to call: delay_risk, demand_forecast and order_facts.
# - system_prompt = Provides instructions that control how the chatbot should behave.
# - "Answer only from tool results" = Tells the chatbot not to invent information that is not supported by tool results.
# - "Past late rates are context, not proof..." = Prevents the chatbot from treating historical shipping statistics as the proven cause of an individual order's risk.
# - "Call the risk a prediction, never a fact..." = Ensures that the chatbot distinguishes between predicted risk and actual delivery outcomes.
# - "Quote actual_outcome word for word." = Instructs the chatbot to reproduce the actual delivery outcome exactly as returned by the tool.
# - "For 'why' questions..." = Instructs the chatbot to call both delay_risk and order_facts when answering questions about why an order has a particular risk.
# - InMemorySaver() = Stores the conversation state in memory so the chatbot can maintain context across multiple questions in the same thread.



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

# - if __name__ == "__main__" = Ensures that the following code runs only when this file is executed directly.
# - config = {"configurable": {"thread_id": "chat"}} = Creates a conversation configuration with a thread ID.
# - thread_id = Identifies the conversation so the LangChain checkpointer can associate messages with the correct conversation history.
# - seen = 0 = Initializes a counter to track how many messages have already been processed.
# - while (question := input("\nAsk (or 'exit'): ")) != "exit" = Continuously asks the user to enter a question until they type "exit".
# - question = Stores the question entered by the user.
# - agent.invoke({"messages": [("user", question)]}, config) = Sends the user's question to the LangChain agent along with the conversation configuration.
# - ["messages"] = Extracts the conversation messages returned by the agent.
# - for m in messages[seen:] = Loops through only the newly generated messages so previously processed messages are not displayed again.
# - getattr(m, "tool_calls", []) = Checks whether the current message contains tool calls. If there are none, it returns an empty list.
# - call["name"] = Gets the name of the tool called by the agent.
# - call["args"] = Gets the arguments passed to that tool.
# - print("tool:", call["name"], call["args"]) = Displays which tool the agent called and the arguments it used.
# - seen = len(messages) = Updates the counter to the current number of messages so that old tool calls are not printed again.
# - messages[-1].content = Extracts the content of the latest message, which contains the chatbot's response.
# - print(messages[-1].content) = Displays the chatbot's answer in the terminal.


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