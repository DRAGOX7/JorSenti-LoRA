# 🎯 JorSenti-LoRA (Version 2)
**Advanced Levantine Dialect Sentiment Analysis**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Enterprise_Grade-EE4C2C?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-MARBERTv2-F9AB00?logo=huggingface)
![Streamlit](https://img.shields.io/badge/Streamlit-Live_UI-FF4B4B?logo=streamlit)

**Project Milestone:** Research & Optimization Phase  
**Developed by:** Abdullah Aljafari (Jordan University of Science & Technology)

---

## 📋 Overview
**JorSenti-LoRA** is an end-to-end Machine Learning Operations (MLOps) pipeline and specialized sentiment diagnostic engine designed to handle the extreme linguistic complexities of the Jordanian/Ammani street dialect. 

Standard NLP models fundamentally fail when processing local slang, sarcasm, and "Neutral" sentiment bias. This project combines loss weighting and context-aware augmentation to adapt a pre-trained Arabic model to hyper-local retail and food delivery (Talabat) data.

## 🛠️ Key Innovations & Engineering

### 1. The "Scalpel" Strategy (Weighted Loss)
Standard datasets for food delivery are heavily skewed toward Positive reviews, creating a "lazy" model that blindly guesses the majority class. To prevent the model from ignoring the **Neutral** class, we engineered a custom **Weighted Cross-Entropy Loss** function:
* **Penalty Ratios:** `[Negative: 1.2, Neutral: 3.0, Positive: 0.8]`
* **The Result:** Neutral F1 reached 0.14 instead of collapsing to 0.00 as in an earlier run, but it is still the weakest class.

### 2. PEFT / LoRA Architecture
Instead of full fine-tuning, we utilized **Low-Rank Adaptation (LoRA)** on the **UBC-NLP/MARBERTv2** foundational base.
* **Efficiency:** Less than 1% of the total parameters were trained, bypassing heavy computational bottlenecks.
* **Hardware:** Optimized for seamless local execution and training on a consumer-grade NVIDIA RTX 4050 GPU.

### 3. Context-Aware Augmentation
We identified a specific attention mechanism failure regarding temperature-sensitive items (the "Ice Cream vs. Pizza" bug). Baseline models flagged the word "بارد" (Cold) as universally Negative.
* **The Fix:** This version includes **500+ targeted synthetic rows** injected into the pipeline to retrain the model's semantic routing, teaching it item-dependent context.

## 🚀 Performance Metrics

Results on the 20% test split (6,004 reviews), from the classification report saved in [`train_v2_lora.ipynb`](train_v2_lora.ipynb):

| Class        | Precision | Recall | F1   | Reviews |
| :----------- | :-------- | :----- | :--- | :------ |
| **Negative** | 0.91      | 0.93   | 0.92 | 1,655   |
| **Neutral**  | 0.23      | 0.10   | 0.14 | 144     |
| **Positive** | 0.96      | 0.97   | 0.97 | 4,205   |

**Overall accuracy: 93.94%. Weighted F1: 0.93.**

**Known limitation:** the model still misses most neutral reviews. They are only about 2% of the test set, and weighting the loss was not enough to fix this.

---

## 📸 Live Demonstrations & Edge Case Analysis
To prove the efficacy of our engineering, we subjected the model to edge cases that traditionally break standard Arabic AI models. 

### Case Study 1: The "Reverse Meaning" jordanian Slang
In Jordanian street slang, words that literally translate to violence, destruction, or negativity are actually used as high-tier compliments. Standard translation and base NLP models grade these as strictly Negative.
* **The Test:** `يا زلمة الشاورما سفاحة، يسعد دين المطعم` (Literal: "The shawarma is a serial killer...")
* **The Test:** `البرجر قطاعة، اشي فاخر على الآخر` (Literal: "The burger is a cutting machine...")
* **The Result:** JorSenti-LoRA successfully maps the Ammani semantic context, scoring all of them with High Positive Confidence.

<h1>Reverse Meaning Slang 1</h1> <img width="1907" height="813" alt="image" src="https://github.com/user-attachments/assets/e7dedb55-c62a-4185-8dd8-0476f565beb0" />

<h1>Reverse Meaning Slang 3</h1><img width="1919" height="865" alt="Screenshot 2026-04-08 174856" src="https://github.com/user-attachments/assets/5696be00-34be-42b7-a8a1-e067e67c99d2" />


### Case Study 2: The "Cold Context" Validation
Proof that our targeted data augmentation (Innovation #3) successfully rewired the model's understanding of temperature modifiers.
* **Negative Context:** `البطاطا باردة ومجلدة مش راضية تتاكل` (Cold and frozen fries) ➡️ **Negative** 🔴
* **Positive Context:** `عصير برتقال بارد يسرح عالقلب` (Cold orange juice) ➡️ **Positive** 🟢
* **Positive Context:** `البوظة وصلت باردة وبتجنن` (Cold ice cream) ➡️ **Positive** 🟢

<h1>Cold Fries</h1> <img width="1919" height="869" alt="image" src="https://github.com/user-attachments/assets/3ddbebac-7683-4536-8350-26f798286bbb" />

<h1>Cold Juice</h1><img width="1918" height="824" alt="image" src="https://github.com/user-attachments/assets/c2381cd5-3b02-4a03-87d2-d69c80a5cf9d" />

<h1>Cold Ice Cream<h1><img width="1919" height="871" alt="Screenshot 2026-04-08 173218" src="https://github.com/user-attachments/assets/7977fc7a-4225-40d7-afe1-8af41b8c4836" />


### Case Study 3: The "Jordanian Shrug" (Neutral Class)
Neutral reviews are the hardest class for this model. These are two hand-picked, middle-ground reviews that it gets right.
* **The Test:** `التوصيل نص نص بس الاكل زاكي` (the delivery is fine but the food was delicous).
* **The Test:** `الاكل منيح بس السعر غالي شوي وما بشبع` (Food is good but expensive and not filling).
* **The Result:** Both are classified as Neutral. These examples are not typical: on the full test set, neutral recall is only 10%.

<h1>Neutral Example 1<h1><img width="1919" height="874" alt="Screenshot 2026-04-08 174447" src="https://github.com/user-attachments/assets/3662ee57-bd85-4c0d-845f-c20330080f4b" />
<h1>Neutral Example 2</h1><img width="1919" height="876" alt="Screenshot 2026-04-08 174344" src="https://github.com/user-attachments/assets/e46cf8c9-844b-4e5d-a785-fc3725f084db" />

---

## 🏃 How to Run (Quick Start)
Want to test the JorSenti-LoRA model locally? Follow these steps to reconstruct the environment and launch the live Streamlit interface.

**1. Clone & Setup:**
Ensure the `talabat_augmented_scalpel` weights folder is in your active directory.
```bash
# It is recommended to use a dedicated Conda environment
conda create -n torch_env python=3.10
conda activate torch_env
