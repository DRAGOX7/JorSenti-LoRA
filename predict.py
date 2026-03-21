import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --- 1. Dynamic Model Loader ---
CHECKPOINT_PATH = "./talabat_arabert_model"
MODEL_NAME = "aubmindlab/bert-base-arabertv02-twitter"

def load_latest_model():
    """Scans the local directory and loads the most recently trained weights."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    try:
        checkpoints = [f for f in os.listdir(CHECKPOINT_PATH) if f.startswith('checkpoint')]
        if not checkpoints:
            raise FileNotFoundError("No checkpoints found. Please run train.py first.")
            
        latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[1]))
        model_path = os.path.join(CHECKPOINT_PATH, latest_checkpoint)
        
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.eval() # Lock the model into evaluation mode
        return tokenizer, model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

# Initialize these globally so they only load into memory once
tokenizer, model = load_latest_model()

# --- 2. The Prediction Function ---
def predict_sentiment(text: str) -> str:
    """Takes an Arabic string and returns the predicted sentiment."""
    if model is None or tokenizer is None:
        return "Error: Model not loaded."

    # Translate text to math
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=-1).item()
    
    # Map the math back to human categories
    sentiment_map = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }
    
    return sentiment_map.get(prediction, "Unknown")

# --- Quick Test Block (Only runs if you execute this file directly) ---
if __name__ == "__main__":
    test_review = "البوظة باردة وممتازة"
    print(f"Review: {test_review}")
    print(f"Prediction: {predict_sentiment(test_review)}")