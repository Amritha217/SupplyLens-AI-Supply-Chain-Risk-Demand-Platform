# This file creates the Streamlit web application for the project.

# This file creates a web application called SupplyLens AI with two main sections: 
# - Ask: A conversational chatbot where users can ask questions about orders, delivery risk and product demand.
# - Review risky orders: A decision-support workflow that identifies risky orders, generates recommendations and asks a human to approve or reject them.



# 1. Import Libraries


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
