import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Talabat Model Comparison", page_icon="⚖️", layout="wide")

st.title("⚖️ Talabat Sentiment: JorSenti-LoRA vs. Baseline MARBERTv2.")
st.markdown(f"**Researcher:** Abdullah | **Institution:** JUST")
st.info("Comparison Mode: Running live inference on both the Standard AraBERTv2 and the JorSenti-LoRA Model.")

# ==========================================
# 2. CACHED MODEL LOADING (Both Models)
# ==========================================
@st.cache_resource(show_spinner="Loading AI Engines into RTX 4050...")
def load_models():
    # Paths
    base_model_name = "UBC-NLP/MARBERTv2"
    lora_path = "./talabat_augmented_scalpel/checkpoint-4503" # Updated to your latest folder
    
    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    # Load the Base Model (Standard AraBERT)
    base_model = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=3)
    
    # Load your Scalpel Model (Peft)
    scalpel_model = PeftModel.from_pretrained(base_model, lora_path, adapter_name="scalpel")
    
    scalpel_model.to("cuda")
    scalpel_model.eval()
    
    return tokenizer, scalpel_model

tokenizer, model = load_models()

# ==========================================
# 3. PREDICTION HELPER
# ==========================================
def get_prediction(text, use_adapter=True):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to("cuda")
    
    with torch.no_grad():
        if use_adapter:
            # Uses your Fine-Tuned Scalpel weights
            outputs = model(**inputs)
        else:
            # Disables the LoRA "sticky notes" to see what the Base Model thinks
            with model.disable_adapter():
                outputs = model(**inputs)
                
        probs = F.softmax(outputs.logits, dim=-1)[0]
        idx = torch.argmax(probs).item()
        return idx, probs.cpu().numpy() * 100

# ==========================================
# 4. USER INTERFACE
# ==========================================
user_input = st.text_area("💬 Enter Jordanian Review:", placeholder="مثال: البوظة باردة...", height=70)

if st.button("🚀 Run Comparison Diagnostic", use_container_width=True):
    if user_input.strip():
        # Run both inferences
        base_idx, base_probs = get_prediction(user_input, use_adapter=False)
        scalpel_idx, scalpel_probs = get_prediction(user_input, use_adapter=True)
        
        labels = ["Negative 🔴", "Neutral ⚪", "Positive 🟢"]
        
        col1, col2 = st.columns(2)
        
        # --- LEFT COLUMN: Baseline MARBERTv2. ---
        with col1:
            st.subheader("🚩 Baseline MARBERTv2.")
            st.write("*(The Pre-trained Baseline)*")
            if base_idx == 0: st.error(f"Result: {labels[base_idx]}")
            elif base_idx == 1: st.info(f"Result: {labels[base_idx]}")
            else: st.success(f"Result: {labels[base_idx]}")
            st.caption(f"Confidence: {base_probs[base_idx]:.1f}%")

        # --- RIGHT COLUMN: YOUR SCALPEL MODEL ---
        with col2:
            st.subheader("🎯 JorSenti-LoRA")
            st.write("*(Fine-tuned + Augmented)*")
            if scalpel_idx == 0: st.error(f"Result: {labels[scalpel_idx]}")
            elif scalpel_idx == 1: st.info(f"Result: {labels[scalpel_idx]}")
            else: st.success(f"Result: {labels[scalpel_idx]}")
            st.caption(f"Confidence: {scalpel_probs[scalpel_idx]:.1f}%")

        st.divider()
        
        # --- MATH BREAKDOWN FOR THE DEFENSE ---
        with st.expander("🔍 View Mathematical Probability Comparison"):
            st.write("This shows how the 'JorSenti-LoRA' weights shifted the model's focus.")
            comp_data = {
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Baseline MARBERTv2. (%)": [base_probs[2], base_probs[1], base_probs[0]],
                "JorSenti-LoRA (%)": [scalpel_probs[2], scalpel_probs[1], scalpel_probs[0]]
            }
            st.table(comp_data)
    else:
        st.warning("Please type something first!")