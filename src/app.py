import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

MODEL_DIR = Path("sentiment_model")

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬")
st.title("💬 Fine-Tuned DistilBERT Sentiment Analyzer")
st.write("Enter an English movie review and the fine-tuned model will predict its sentiment.")

@st.cache_resource
def load_model():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            "Model folder not found. Train the model in Google Colab and place "
            "the downloaded sentiment_model folder beside app.py."
        )
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()
    return tokenizer, model

try:
    tokenizer, model = load_model()
    review = st.text_area("Your review", placeholder="The movie was amazing...")
    if st.button("Analyze sentiment", type="primary"):
        if not review.strip():
            st.warning("Please enter some text first.")
        else:
            inputs = tokenizer(review, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                logits = model(**inputs).logits
                probabilities = torch.softmax(logits, dim=-1)[0]
            predicted_id = int(torch.argmax(probabilities))
            label = model.config.id2label.get(predicted_id, str(predicted_id))
            confidence = float(probabilities[predicted_id]) * 100
            st.success(f"Predicted sentiment: {label}")
            st.metric("Confidence", f"{confidence:.2f}%")
            st.caption("Confidence is the model's probability for its selected class, not a guarantee that the prediction is correct.")
except Exception as error:
    st.error(str(error))
