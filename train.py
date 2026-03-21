import pandas as pd
import torch
import mlflow
import os
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset

# --- 1. Configuration & MLflow Setup ---
MODEL_NAME = "aubmindlab/bert-base-arabertv02-twitter"
DATA_PATH = "com.talabat_ar_reviews_AUGMENTED_30k.csv"
OUTPUT_DIR = "./talabat_arabert_model"

mlflow.set_experiment("Talabat_Sentiment_Analysis")

# --- 2. PyTorch Dataset Class ---
class TalabatDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def run_training():
    print(f"🚀 Starting AraBERT Training Pipeline...")
    
    # --- 3. Data Loading & Tokenization ---
    df = pd.read_csv(DATA_PATH).dropna(subset=['clean_content'])
    texts = df['clean_content'].astype(str).tolist()
    labels = df['sentiment_label'].tolist()

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

    train_dataset = TalabatDataset(train_encodings, train_labels)
    val_dataset = TalabatDataset(val_encodings, val_labels)

    # --- 4. Model Definition ---
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # --- 5. Train & Log ---
    with mlflow.start_run(run_name="AraBERT_Production_Run"):
        mlflow.log_param("Architecture", MODEL_NAME)
        mlflow.log_param("Dataset_Size", len(df))
        
        print("⚙️ Training model on GPU...")
        trainer.train()
        
        print("✅ Training Complete. Weights saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    run_training()