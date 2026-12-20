"""InsureOps Databricks App skeleton. The tabs are placeholders until later phases."""

import streamlit as st

st.set_page_config(page_title="InsureOps", layout="wide")
st.title("InsureOps")

chat, incidents, approvals = st.tabs(["Chat", "Incidents", "Approvals"])

with chat:
    st.subheader("Ask about claims data or policy wording")
    st.info("The agents are not connected yet. This arrives with the Analyst and Policy agents.")
    st.chat_input("Ask a question", disabled=True)

with incidents:
    st.subheader("Data-quality incidents")
    st.info("No incidents to show. The DataOps agent will list failed expectations here.")

with approvals:
    st.subheader("Fixes waiting for approval")
    st.info("Nothing to approve. Proposed SQL fixes will appear here before any issue is opened.")
