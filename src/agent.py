# This code file contains the AI agent for our project. 
# It combines Phase 1 late-delivery prediction model and Phase 2 demand forecasting model, and a Groq-powered LLM to recommend actions for risky orders.


# 1. Import the libraries



import json
from typing import TypedDict
import pandas as pd
from dotenv import load_dotenv 
from langchain_groq import ChatGroq 
from langgraph.graph import StateGraph , START , END
from langgraph.types import interrupt , Command
from langgraph.checkpoint.memory import InMemorySaver 
from tools import ROOT , AS_OF , orders , pipeline , threshold , forecast_demand 



# 2. Connecting to Groq




load_dotenv(ROOT / ".env")

llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    temperature = 0
)



# 3. Defining the agent's state


class State(TypedDict , total = False):
    risky : list
    plan  : str
    status : str




# 4. Create Node 1: Finding risky orders

def find_risky(state):

    recent = orders[
        orders["order_date"] >= AS_OF - pd.Timedelta(days = 3)
        ].copy()
    

    cols = pipeline.named_steps["prep"].feature_names_in_

    recent["risk"] = pipeline.predict_proba(recent[cols])[: , 1]   

    top = recent.groupby("Order Id")["risk"].max()

    top = top[top >= threshold].nlargest(5) 

    risky = []

    for oid , risk in top.items():
        rows = recent[recent["Order Id"] == oid]
        risky.append({
            "order_id" : int(oid),
            "risk" : round(float(risk) , 3),
            "shipping_mode" : rows["Shipping Mode"].iloc[0],
            "order_value" : round(float(rows["Order Item Total"].sum()), 2),
            "products" : rows["Product Name"].unique().tolist()
        })

    return {"risky" : risky}




# 5. Create Node 2: Adding demand forecasts


def add_demand(state):

    risky = [
        {
            **o,
            "next_week_demand" : {
                p: forecast_demand(p).get("next_week_units")
                for p in o["products"]
            }
        }
        for o in state["risky"]
    ]


    risky.sort(
        key = lambda o: o["risk"] * o["order_value"],
        reverse = True
    )

    return {"risky" : risky}



# 6. Create Node 3: Generating AI recommendations


def recommend(state):

    for o in state["risky"]:
        demand = sum(
            v or 0 for v in o["next_week_demand"].values()
        )

        o["action"] = (
            "Warn the customer of a possible delay; check demand manually"
            if demand == 0
            else "Escalate with the carrier and check stock for the products"
        )

        # Additional action for First Class shipping

        if o["shipping_mode"] == "First Class":
            o["action"] += "; review the promised First Class delivery time"

    prompt = (
        "Write one short line per order with its ID, risk and action. "
        "Keep each action exactly as given. A risk at or above the threshold means "
        "likely late. Never say an order will arrive on time. A demand of 0 means "
        "no recent sales in our data, not certain future demand.\n"
        f"Threshold: {threshold}\n"
        f"Orders: {json.dumps(state['risky'])}"
    )

    return {"plan": llm.invoke(prompt).content}




# 7. Create Node 4: Human approval

def approval(state):

    answer = interrupt({"plan" : state["plan"]})

    return {
        "status" : "approved" if answer == "yes" else "rejected"
    }



# 8. Building the LangGraph workflow

graph = StateGraph(State)

for node in (find_risky , add_demand , recommend , approval):
    graph.add_node(node.__name__ , node)

graph.add_edge(START , "find_risky")

graph.add_conditional_edges(
    "find_risky",
    lambda s : "add_demand" if s["risky"] else END,
    ["add_demand" , END]
)

graph.add_edge("add_demand", "recommend")

graph.add_edge("recommend", "approval")

graph.add_edge("approval", END)


# 9. Saving the workflow


app = graph.compile(checkpointer = InMemorySaver())


# 10. Running the agent


if __name__ == "__main__":

    config = {"configurable": {"thread_id": "1"}}
    
    result = app.invoke({}, config)

    if "__interrupt__" in result:
        print(result["__interrupt__"][0].value["plan"])
        answer = input("Approve? (yes/no): ").strip().lower()
        print("Status:", app.invoke(Command(resume=answer), config)["status"])

    else:
        print("No risky orders found")
