import sys
import json
import pandas as pd
import streamlit as st

from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from part_i_agent import CustomerSupportAgent


# CONFIGURATION
st.set_page_config(
    page_title="Airtel Care Retention",
    page_icon="📡",
    layout="wide"
)

DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"


# LOAD DATA
@st.cache_data
def load_data():

    subscribers = pd.read_csv(
        DATA / "clean" / "subscribers.csv"
    )

    tickets = pd.read_csv(
        DATA / "clean" / "tickets.csv"
    )

    usage = pd.read_csv(
        DATA / "clean" / "monthly_usage.csv"
    )

    return subscribers, tickets, usage


subscribers, tickets, usage = load_data()


# INITIALIZE AGENT
@st.cache_resource
def load_agent():
    return CustomerSupportAgent()


agent = load_agent()


# SIDEBAR
st.sidebar.title("📡 Airtel Care")
st.sidebar.caption("Customer Retention Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Customer Support",
        "Churn Model",
        "Data Overview"
    ]
)


# DASHBOARD
if page == "Dashboard":

    st.title("📊 Airtel Customer Retention Dashboard")

    st.caption(
        "Customer Analytics | Machine Learning | AI Support"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Subscribers",
        f"{len(subscribers):,}"
    )

    col2.metric(
        "Support Tickets",
        f"{len(tickets):,}"
    )

    col3.metric(
        "Usage Records",
        f"{len(usage):,}"
    )

    col4.metric(
        "Knowledge Articles",
        16
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Contract Distribution")

        if "contract" in subscribers.columns:

            st.bar_chart(
                subscribers["contract"].value_counts()
            )

    with right:

        st.subheader("Support Ticket Categories")

        if "category" in tickets.columns:

            st.bar_chart(
                tickets["category"].value_counts()
            )

    st.subheader("Recent Subscribers")

    st.dataframe(
        subscribers.head(10),
        width="stretch"
    )


# CUSTOMER SUPPORT
elif page == "Customer Support":

    st.title("🤖 AI Customer Support")

    st.caption(
        "Ask questions about billing, plans, technical issues and services."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "How can I help you today?"
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        result = agent.process(question)

        answer = result["answer"]

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        with st.chat_message("assistant"):

            st.write(answer)

            st.caption(
                f"Intent: {result['intent']} | "
                f"Priority: {result['priority']}"
            )

            st.caption(
                f"Source: {result['source']}"
            )

            st.caption(
                f"Action: {result['action']}"
            )


# CHURN MODEL
elif page == "Churn Model":

    st.title("📈 Customer Churn Prediction")

    metrics_file = OUTPUT / "model_metrics.json"

    if metrics_file.exists():

        with open(metrics_file, "r") as file:
            metrics = json.load(file)

        st.subheader("Model Performance")

        st.json(metrics)

    comparison_file = OUTPUT / "model_comparison.csv"

    if comparison_file.exists():

        comparison = pd.read_csv(comparison_file)

        st.subheader("Model Comparison")

        st.dataframe(
            comparison,
            width="stretch"
        )

        st.subheader("Model Accuracy Comparison")

        if "model" in comparison.columns and "cv_accuracy_mean" in comparison.columns:

            st.bar_chart(
                comparison.set_index("model")["cv_accuracy_mean"]
            )

    st.info(
        "The trained churn model is available in the outputs folder."
    )


# DATA OVERVIEW
elif page == "Data Overview":

    st.title("🗄️ Dataset Explorer")

    dataset = st.selectbox(
        "Select Dataset",
        [
            "Subscribers",
            "Tickets",
            "Monthly Usage"
        ]
    )

    datasets = {
        "Subscribers": subscribers,
        "Tickets": tickets,
        "Monthly Usage": usage
    }

    selected = datasets[dataset]

    st.subheader(dataset)

    st.write("Total Rows:", len(selected))
    st.write("Total Columns:", len(selected.columns))

    st.dataframe(
        selected,
        width="stretch"
    )

    st.subheader("Missing Values")

    missing = selected.isna().sum()

    st.bar_chart(missing)


# FOOTER
st.sidebar.divider()

st.sidebar.caption(
    "Airtel Care Retention | AI & Data Analytics Project"
)