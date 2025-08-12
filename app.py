import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification, AutoModelForSequenceClassification
import re

# -----------------------------
# Load Model and Tokenizer
# -----------------------------
@st.cache_resource
def load_model():
    # model = BertForSequenceClassification.from_pretrained('./saved_bert_model') # Loading locally
    model = AutoModelForSequenceClassification.from_pretrained("Ahmad-Yezdan/fake-news-bert") # Loading from hugging face
    tokenizer = BertTokenizer.from_pretrained('./saved_bert_tokenizer')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device

model, tokenizer, device = load_model()

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^A-Za-z0-9\s]', '', text)
    return text.lower().strip()

# -----------------------------
# Prediction Function
# -----------------------------
def predict_fake_news(text):
    text = clean_text(text)
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=128).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs).item()
        confidence = probs[0][pred].item()
    return "Fake" if pred == 1 else "Real", confidence

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📰 Fake News Detection App (BERT)")
st.write("Paste a news headline or article snippet below to check if it's **real** or **fake**.")

user_input = st.text_area("Enter news text here:")

if st.button("Predict"):
    if user_input.strip():
        label, confidence = predict_fake_news(user_input)
        st.subheader(f"Prediction: {label}")
        st.write(f"Confidence: {confidence:.4f}")
    else:
        st.warning("Please enter some text.")
