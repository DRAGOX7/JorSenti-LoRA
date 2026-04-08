# 🎯 JorSenti-LoRA (Version 2)

**Project Milestone:** Research & Optimization Phase  
**Developed by:** The Debuggers (Jordan University of Science & Technology)

---

## 📋 Overview

**JorSenti-LoRA** is a specialized sentiment diagnostic engine designed to handle the linguistic complexities of the Jordanian dialect. While standard models often struggle with local slang and "Neutral" sentiment bias, this version introduces a surgical approach to weights and context.

## 🛠️ Key Innovations

### 1. The "Scalpel" Strategy (Weighted Loss)

Standard datasets for food delivery are heavily skewed toward Positive reviews. To prevent the model from ignoring the **Neutral** class, we implemented a **Weighted Cross-Entropy Loss** function:

- **Penalty Ratios:** `[Negative: 1.2, Neutral: 3.0, Positive: 0.8]`
- This "Scalpel" approach forces the gradient descent to prioritize learning the features of the minority Neutral class.

### 2. PEFT / LoRA Architecture

Instead of full fine-tuning, we utilized **Low-Rank Adaptation (LoRA)** on the **MARBERTv2** base.

- **Efficiency:** Only ~1% of the total parameters were trained.
- **Hardware:** Optimized for local execution on an **NVIDIA RTX 4050 GPU**.

### 3. Context-Aware Augmentation

We identified a specific failure point regarding temperature-sensitive items (the "Ice Cream vs. Pizza" bug). This version includes **500+ targeted synthetic rows** to retrain the attention mechanism.

## 🚀 Performance Metrics

| Metric             | Baseline (v1) | JorSenti-LoRA (v2) |
| :----------------- | :------------ | :----------------- |
| **Accuracy**       | 86.2%         | **94.35%**         |
| **F1-Score**       | 84.1%         | **93.87%**         |
| **Neutral Recall** | 22.0%         | **78.5%**          |

## 🏃 How to Run

1. Ensure the `talabat_augmented_scalpel` folder is in this directory.
2. Install dependencies: `pip install -r ../requirements.txt`
3. Launch the Dashboard:
   ```bash
   streamlit run app_v2.py
   ```
