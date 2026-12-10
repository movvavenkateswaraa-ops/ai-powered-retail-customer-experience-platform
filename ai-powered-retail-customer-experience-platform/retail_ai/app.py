"""AI-Powered Retail Customer Experience Platform. Run: streamlit run app.py"""

import streamlit as st

import engine

st.set_page_config(page_title="Retail AI Platform", layout="wide")
st.title("AI-Powered Retail Customer Experience Platform")
st.caption("Demo using made-up sample data")


@st.cache_data
def load_purchases():
    return engine.generate_purchases()


@st.cache_resource
def load_sentiment_model():
    return engine.train_sentiment()


purchases = load_purchases()
tab1, tab2, tab3, tab4 = st.tabs(
    ["Recommendations", "Customer Segments", "Review Sentiment", "Chatbot"]
)

with tab1:
    customer = st.selectbox("Customer ID", sorted(purchases.customer_id.unique()))
    st.subheader("Purchase history")
    st.dataframe(purchases[purchases.customer_id == customer][["product", "price"]])
    st.subheader("Recommended for this customer")
    for item in engine.recommend(purchases, customer):
        st.write(f"- {item} (${engine.PRICES[item]})")

with tab2:
    segments = engine.segment_customers(purchases)
    st.subheader("Customers in each segment")
    st.bar_chart(segments.segment.value_counts())
    st.subheader("Average per segment")
    st.dataframe(segments.groupby("segment")[["orders", "total_spend"]].mean().round(1))

with tab3:
    review = st.text_input("Type a customer review", "very good quality")
    if review:
        label, score = engine.sentiment(load_sentiment_model(), review)
        st.metric("Sentiment", label, f"{score:.0%} positive", delta_color="off")

with tab4:
    message = st.text_input("Ask a question", "What is your return policy?")
    if message:
        st.info(engine.chatbot(message))
