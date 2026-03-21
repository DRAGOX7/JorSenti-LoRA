import streamlit as st
from predict import predict_sentiment, model

# --- UI Configuration ---
st.set_page_config(page_title="Talabat Sentiment Analyzer", page_icon="🍔")

st.title("Talabat Sentiment Analyzer 🤖")
st.write("Type a Levantine Arabic review below, and the AraBERT neural network will instantly classify its sentiment.")

# --- Model Loading Status ---
# We check if the model successfully loaded from your predict.py script
if model is not None:
    st.success("✅ AraBERT Engine Loaded Successfully!")
else:
    st.error("🚨 Error: Could not find the model weights. Did you run train.py first?")

# --- User Input ---
user_input = st.text_area("Enter a restaurant review (Arabic):")

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review first.")
    else:
        # Pass the text to your modular predict.py script
        result = predict_sentiment(user_input)
        
        # Display the result with the correct colors
        if result == "Positive":
            st.success(f"🌟 Positive Sentiment Detected")
        elif result == "Negative":
            st.error(f"🚨 Negative Sentiment Detected")
        else:
            st.info(f"😐 Neutral Sentiment Detected")