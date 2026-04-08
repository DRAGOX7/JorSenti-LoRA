import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# --- 1. JORSENTI CONFIG ---
MODEL_NAME = "UBC-NLP/MARBERTv2"
CHECKPOINT_PATH = "./talabat_augmented_scalpel" 

def load_jorsenti():
    print("🧠 Loading JorSenti-LoRA (V2 Masterpiece)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Find latest checkpoint
    checkpoints = [f for f in os.listdir(CHECKPOINT_PATH) if f.startswith('checkpoint')]
    latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[1]))
    model_path = os.path.join(CHECKPOINT_PATH, latest_checkpoint)

    # Load Base + LoRA Layers
    base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    model = PeftModel.from_pretrained(base_model, model_path)
    
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return tokenizer, model

tokenizer, model = load_jorsenti()

def predict_v2(text: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=-1).item()
    
    sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    return sentiment_map.get(prediction, "Unknown")

if __name__ == "__main__":
    print(f"Result: {predict_v2('البوظة باردة وزاكية')}")