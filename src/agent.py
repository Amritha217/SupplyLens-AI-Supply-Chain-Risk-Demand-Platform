# This cde file contains the AI agent for our project. 
# It combines Phase 1 late-delivery prediction model and Phase 2 demand forecasting model, and a Groq-powered LLM to recommend actions for risky orders.
# Also we use LangGraph to control the workflow and asks a human to approve or reject the AI's recommendations before finishing.


# 1. Import the libraries

# - json =  Converts Python objects into JSON text for the LLM.
# - TypedDict = Defines the structure of the agent's shared state. We use it because LangGraph workflow passes information between different functions. We need a common structure for that information. We define that structure om class State.
# - pandas = Processes order and demand data.
# - load_dotenv = Loads API keys and environment variables from .env.
# - ChatGroq = Connects to the Groq-hosted language model.
# - StateGraph = Builds the agent workflow graph.
# - START, END = Define where the workflow begins and finishes.
# - interrupt = Pauses the workflow for human input.
# - Command = Resumes a paused workflow with the human's response.
# - InMemorySaver = Saves workflow state in memory. When the workflow pauses for human approval, it needs to remember the information it has already processed.
# - ROOT = Gives the project root directory.
# - AS_OF = Defines the reference date for historical analysis.
# - orders = Contains the order dataset loaded in tools.py
# - pipeline = the trained late-delivery prediction pipeline
# - threshold = The risk probability threshold used to classify risky orders.
# - forecast_demand =	Function that forecasts next week's demand for a product.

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

# - load_dotenv(ROOT / ".env") = Loads environment variables from your project's .env file.
# - llm = ChatGroq => Creates the language model connection. 
# - model = specifies which model to use.
# - temperature=0 => encourages more consistent, less random responses.


load_dotenv(ROOT / ".env")

llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    temperature = 0
)



# 3. Defining the agent's state

# - State is like a shared notebook that all the agent's workflow steps can read and update.
# - It contains 3 fields : risky , plan , status
# - risky = List of orders identified as risky.
# - plan = AI-generated recommendations.
# - status = Whether the recommendations were approved or rejected.
# - total=False => It means these dictionary fields are not all required to be present at the beginning. For example, intially the state can be empty. After that the first node can conatin risky list, later it may contain the recommendations and approval status too.

class State(TypedDict , total = False):
    risky : list
    plan  : str
    status : str




# 4. Create Node 1: Finding risky orders

# - This function identifies orders that have a high probability of late delivery. It uses the Phase 1 trained ML model.
# -  state = contains the current workflow information. The function receives the state and returns updated information.
# - orders = This is the order dataset imported from tools.py
# - AS_OF = This is your reference date.
# - pd.Timedelta(days=3) = Represents a time period of three days.
# - AS_OF - pd.Timedelta(days=3) =>  calculates the date three days before the reference date.
# - orders["order_date"] >= AS_OF - pd.Timedelta(days=3) => selects orders from that date onwards. We do this because ,We don't want to analyze every order in the dataset. We want to identify recent orders that may need immediate attention. Note that this is a historical simulation based on AS_OF, not a live current-date monitoring system.
# - cols = pipeline.named_steps["prep"].feature_names_in_ => Our trained ML pipeline contains multiple steps. One of those steps is called "prep". It is responsible for preprocessing the input features. feature_names_in_ gives us the feature names that the preprocessing step expects. We do this because, the prediction model must receive the same input features it was trained to use, in the expected order. This helps avoid feature mismatch errors.
# - recent["risk"] = pipeline.predict_proba(recent[cols])[:, 1] => This is the main machine learning prediction step. 
# - recent[cols] = Selects only the features expected by the trained model.
# - pipeline.predict_proba() => Calculates the probability of each possible class. It generates probability of each orders fr bth class 0 and class 1
# - [:, 1] = Selects the probability in the second column for every row. We select the second column that contains the probability a order belongs to class 1 or not.
# - top = recent.groupby("Order Id")["risk"].max() => Our dataset may contain multiple rows for the same order because one order can contain multiple products. We group the rows by Order ID and calculate the maximum risk. Here maximum risk is the highest risk present within order among a group of products. Say for Order ID 101 we have to products - product A with risk 0.70 and product B with risk 0.85. Here we select the maximum risk which is 0.85. This is a conservative ranking approach. It does not mean the overall probability of the entire order being late has been mathematically calculated from all its products.
# - top[top >= threshold] => Keeps only orders whose predicted risk is greater than or equal to the threshold.
# - .nlargest(5) => Selects the five highest risk values. We do this because we want the system to focus on the five most risky orders rather than overwhelming the supply chain team with every order.
# - risky = [] => We create an empty list. We will store the details of the selected orders in this list.
# - for oid, risk in top.items(): = We will loop through the selected orders. oid is the Order ID, risk represents the predicted risk.
# - rows = recent[recent["Order Id"] == oid] => This filters the dataset to get all product rows belonging to the current order. For example, if order 101 contains Product A and Product B, both rows are selected.
# - risky.append => create a dictionary containing the important information about each risky order
# - order_id = Converts the order ID to a normal Python integer
# - risk = Stores predicted risk rounded to three decimal places.
# - shipping_mode = Gets the shipping mode for the order.
# - order_value = Adds the values of all product rows in the order.
# - products = Gets the unique product names in the order.
# - return {"risky": risky} = This returns the updated state containing the selected risky orders. Because the next LangGraph function, add_demand(), needs this information.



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

# - This is where Phase 2 connects to Phase 1.
# - For every risky order we get the product list , we call the forecast_demand() function for each product and add the next week's forecast to the order information
# - state = It receives the state containing the risky orders.
# - for o in state["risky"] = Loops through every risky order.
# - **o = Copies all the existing information from that order dictionary into a new dictionary.
# - for p in o["products"] = Loops through every product in that order.
# - forecast_demand(p) => Calls your Phase 2 forecasting function from tools.py.
# - .get("next_week_units") => Extracts only the next week's forecast value.
# -  p: forecast_demand(p).get("next_week_units") => Creates a dictionary with the product names as keys and forecast values as values. This will be added to the risky list returned from node 1. We do this because we want to consider both delivery risk and future product demand when preparing supply chain recommendations.
# - risky.sort => This sorts orders using a ranking score: Priority Score = Risk * Order Value.
# - lambda o: o["risk"] * o["order_value"] => A lambda is a short anonymous function. Here it means take one order and calculate its risk multiplied by its order value.
# - reverse=True => It sorts from highest to lowest. We want high-risk, high-value orders to receive greater attention.
# - return {"risky": risky} = The updated risky orders now contains : order id, risk , shipping mode , order value , products , next week's demand forecast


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


# - This function generates supply chain recommendations. It uses both Python business rules and your Groq LLM.
# - state = It receives the updated state from add_demand().
# - for o in state["risky"]: We examine each risky order individually.
# - demand = sum(v or 0 for v in o["next_week_demand"].values()) => This represents the sum of the next-week product forecasts for that order's product list.
# - .values() = Extracts the forecast values from the demand dictionary. i.e for next week how many units can we expect for each product. Here it is extracted as a list.
# - v or 0 = If a forecast value is missing or None, it substitutes zero.
# - sum() = Adds the forecast values together.
# - o["action"] = This is a conditional expression. If total forecast demand is zero, recommend warning the customer and checking demand manually. Otherwise, recommend escalating with the carrier and checking stock.
# - if o["shipping_mode"] == "First Class":=> This checks whether the order uses First Class shipping. 
# - llm.invoke(prompt).content = Sends the prompt to Groq and retrieves the generated response. If yes, it adds another action to the existing recommendation. We do this because First Class shipping has a different delivery expectation, so we want the supply chain team to review its promised delivery time.
# - f"Threshold: {threshold}\n" => Adds the actual threshold value to the prompt.
# json.dumps(state["risky"]) => This converts the list of risky orders into text that can be included in the prompt sent to the LLM.
# - return {"plan": llm.invoke(prompt).content} = plan stores the generated response in the workflow state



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

# - Its purpose is to pause the workflow and ask a human to approve or reject the AI-generated plan.
# - answer = interrupt({"plan": state["plan"]}) => This is a LangGraph function. It pauses the workflow and presents the plan as an interruption payload.
# - interrupt() pauses the LangGraph workflow and exposes the recommendation to the human operator.
# - This is called Human-in-the-Loop (HITL). It means the AI can analyze and recommend, but a human remains responsible for the decision
# - return {"status": "approved" if answer == "yes" else "rejected"} = This checks the human's answer. If the answer is "yes", status becomes "approved". Otherwise, status becomes "rejected". We want the workflow to record whether the human accepted or rejected the recommendation.
def approval(state):

    answer = interrupt({"plan" : state["plan"]})

    return {
        "status" : "approved" if answer == "yes" else "rejected"
    }



# 8. Building the LangGraph workflow

# - This creates the graph and registers four nodes.

# graph = StateGraph(State) = This creates a new LangGraph workflow using the State structure we defined earlier.
# - for node in (find_risky, add_demand, recommend, approval) => This loops through our four functions and adds each one to the graph. node = Represents the current function in the loop , node.__name__ = Gets the function's name.
# - graph.add_node() = Registers the function as a node in the workflow.
# - graph.add_conditional_edges = It decides what happens after find_risky() finishes. Here "find_risky" is the node after which we want to make a routing decision. 
# - lambda s: "add_demand" if s["risky"] else END = This is the routing function. It checks whether the risky order list contains any orders. If s["risky"] is not empty add_demand function runs and the workflow continues to demand forecasting else if its empty the workflow stops. We do this because there is no reason to run demand forecasting and generate recommendations if no risky orders have been found.
# - graph.add_edge("add_demand", "recommend") = After adding demand forecasts, the workflow moves to the recommendation function.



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

# - This compiles the graph into an executable application.
# - InMemorySaver() stores the workflow's state in memory.
# - This is important because your agent needs to remember where it paused when waiting for human approval.
# - One limitation: the state is lost when the Python process ends. For a production application, you would normally use persistent checkpoint storage.

app = graph.compile(checkpointer = InMemorySaver())


# 10. Running the agent

# - if __name__ == "__main__": => It means the following code runs only when this file is executed directly.
# - config = {"configurable": {"thread_id": "1"}} => A thread ID identifies a particular workflow conversation or execution thread. LangGraph uses it to associate the execution with its saved state. Here, "1" is the identifier for this workflow run.
# - result = app.invoke({}, config) => app.invoke() executes the compiled LangGraph workflow.
# - {} = Provides an empty initial state. The workflow starts with no risky orders or recommendations. As it progresses, each node adds information.
# - config = Provides the thread ID so LangGraph can save and retrieve the workflow state.
# - if "__interrupt__" in result: => This checks whether LangGraph paused the workflow using interrupt(). If it did, the result contains a special __interrupt__ entry.
# - print(result["__interrupt__"][0].value["plan"]) = This extracts the recommendation from the interruption payload and prints it.
# - result["__interrupt__"] gets the interruption information.
# - [0] gets the first interruption.
# - .value gets the data passed to interrupt().
# - ["plan"] extracts the recommendation.
# - answer = input("Approve? (yes/no): ").strip().lower() = This asks the user to enter a response.
# - print("Status:", app.invoke(Command(resume=answer), config)["status"]) = This is how we resume the paused workflow.


if __name__ == "__main__":

    config = {"configurable": {"thread_id": "1"}}
    
    result = app.invoke({}, config)

    if "__interrupt__" in result:
        print(result["__interrupt__"][0].value["plan"])
        answer = input("Approve? (yes/no): ").strip().lower()
        print("Status:", app.invoke(Command(resume=answer), config)["status"])

    else:
        print("No risky orders found")