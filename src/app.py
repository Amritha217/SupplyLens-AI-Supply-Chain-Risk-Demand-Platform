# This file creates the Streamlit web application for the project.

# This file creates a web application called SupplyLens AI with two main sections: 
# - Ask: A conversational chatbot where users can ask questions about orders, delivery risk and product demand.
# - Review risky orders: A decision-support workflow that identifies risky orders, generates recommendations and asks a human to approve or reject them.



# 1. Import Libraries

# - uuid is a Python library used to generate unique identifiers. Our this application needs unique thread IDs for conversations and workflow executions. For example, two users might start separate conversations. We don't want their conversation histories to get mixed up. A unique thread ID helps keep their states separate.
# - Streamlit is a Python framework used to build interactive web applications.
# - Command is a LangGraph object used to control workflow execution. It resumes the paused workflow.
# - from agent import app as review_graph = This imports the compiled LangGraph application from your agent.py file.
# - from chat import agent = This imports the conversational LangChain agent from your chat.py file.

import uuid
import streamlit as st
from langgraph.types import Command
from agent import app as review_graph
from chat import agent


# 2. Create title applicatin , caption , 2 tabs

st.title("SupplyLens AI")
st.caption("Historical data demo. Predictions can be wrong.")
ask_tab, review_tab = st.tabs(["Ask", "Review risky orders"])


# 3. Tab 1: Ask

# - with ask_tab => with tells Streamlit that the UI elements indented underneath belong inside the Ask tab
# - st.session_state => Streamlit reruns your Python script when a user interacts with the application like when user clicks button or enters a qns. st.session_state allows us to preserve information between these reruns during the active Streamlit session.
# - setdefault() => It checks whether a particular key already exists. If it doesn't exist, it creates that key with the provided default value.
# - st.session_state.setdefault("thread", str(uuid.uuid4())) => This is where we create the key. First Check whether "thread" already exists. If it exists, keep the existing thread ID. If it doesn't exist, generate a new UUID and save it.
# - The LangChain agent uses conversation memory through a checkpointer. It needs a thread ID to identify which conversation belongs to which user session.
# - with st.form("ask", clear_on_submit=True): => Creates a form that groups user input and submission controls. "ask" is the form's unique identifier. clear_on_submit=True clears the form fields after submission.
# - q = st.text_input("Question") = Creates a text box where the user can type a question.
# - sent = st.form_submit_button("Ask") = Creates a submit button inside the form. When the user clicks it, Streamlit submits the form. The result is stored in sent.
# - if sent and q: = This condition checks two things: was the form submitted and did the user eneter the qns
# - config = {"configurable": {"thread_id": st.session_state.thread} => This creates a configuration dictionary for the LangChain agent. It contains the thread ID we created earlier. The thread ID allows the agent's checkpointer to associate messages with the correct conversation.
# - result = agent.invoke({"messages": [("user", q)]}, config) = Send the question to the agent
# - agent.invoke() = Calls the LangChain agent.
# - {"messages": [("user", q)]} = Provides the user's question as a message.
# - config = Passes the thread ID.
# - st.markdown(f"**You:** {q}") = st.markdown() displays Markdown-formatted text.The f before the string allows us to insert the value of q which is qns
# - st.markdown(result["messages"][-1].content) = Display the AI's response
# - result["messages"] = Gets the conversation messages returned by the agent.
# - [-1] = Selects the last message in the list. For example, we have messages = ["Question", "Tool result", "Final answer"], so we select answer



with ask_tab:
    st.session_state.setdefault("thread", str(uuid.uuid4()))
    with st.form("ask", clear_on_submit=True):
        q = st.text_input("Question")
        sent = st.form_submit_button("Ask")
    if sent and q:
        config = {"configurable": {"thread_id": st.session_state.thread}}
        result = agent.invoke({"messages": [("user", q)]}, config)
        st.markdown(f"**You:** {q}")
        st.markdown(result["messages"][-1].content)



# 4. Tab 2 : Review risky orders
        
# - This tab connects to your LangGraph workflow in agent.py. 
# - with review_tab = This tells Streamlit that the UI elements underneath belong to the Review risky orders tab.
# - if st.button("Find risky orders") = Creates an interactive button. When the user clicks it, the condition becomes true and the indented code executes.
# - st.session_state.review = This creates a new thread ID for the review workflow. we use a separate thread from the Ask tab. Because the Ask tab uses the LangChain conversational agent and Review tab uses the LangGraph workflow. They perform different tasks and should have separate thread states. The review thread ID is saved in st.session_state.review so it remains available when the application reruns.
# - result = review_graph.invoke({}, st.session_state.review) => This executes your compiled LangGraph application. 
# - pause = result.get("__interrupt__") = Check whether the workflow paused. When a workflow pauses, the result contains the special key: "__interrupt__". .get() attempts to retrieve that key.
# - st.session_state.plan = pause[0].value["plan"] if pause else None = This is a conditional expression.. It means - If pause exists, extract the recommendation. - Otherwise, store None.
# - pause[0] = Gets the first interruption.
# - .value = Gets the information passed into the interrupt() function.
# - st.session_state.status = None if pause else "No risky orders found" = It is a conditonal expression. If the workflow paused, it means a recommendation is waiting for approval.
# - if st.session_state.get("plan"):  This checks whether a recommendation exists. If plan contains text, the following UI elements are displayed.    
# - st.markdown(st.session_state.plan) = Displays the AI-generated recommendation on the webpage.



with review_tab:
    if st.button("Find risky orders"):
        st.session_state.review = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = review_graph.invoke({}, st.session_state.review)
        pause = result.get("__interrupt__")
        st.session_state.plan = pause[0].value["plan"] if pause else None
        st.session_state.status = None if pause else "No risky orders found"
    if st.session_state.get("plan"):
        st.markdown(st.session_state.plan)
        yes, no = st.columns(2)
        answer = "yes" if yes.button("Approve") else "no" if no.button("Reject") else None
        if answer:
            result = review_graph.invoke(Command(resume=answer), st.session_state.review)
            st.session_state.status, st.session_state.plan = result["status"], None
            st.rerun()
    if st.session_state.get("status"):
        st.info(st.session_state.status)