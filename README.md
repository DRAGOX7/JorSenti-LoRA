# 🍔 JorSenti-LoRA

[![Live Demo - HF Spaces](https://img.shields.io/badge/Live_Demo-HuggingFace_Spaces-F9AB00?style=for-the-badge&logo=huggingface)](https://huggingface.co/spaces/Dragox2005/JorSenti-LoRA)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_UI-FF4B4B?style=for-the-badge&logo=streamlit)]()
[![Docker](https://img.shields.io/badge/Docker-Optimized-2496ED?style=for-the-badge&logo=docker&logoColor=white)]()

**Project Milestone:** End-to-End MLOps & Research Phase  
**Developed by:** Abdullah Aljafari (Jordan University of Science & Technology)

---

## 🚀 Live Web Application

The latest iteration of the model (JorSenti-LoRA) is containerized and currently hosted live on Hugging Face Spaces. 
👉 **[Click here to test the live diagnostic engine](https://huggingface.co/spaces/Dragox2005/JorSenti-LoRA)**

---

## 📋 Overview

This project is an end-to-end Machine Learning Operations (MLOps) pipeline and specialized sentiment diagnostic engine. Standard NLP models fundamentally fail when processing local slang, sarcasm, and "Neutral" sentiment bias. 

We built this pipeline to handle the extreme linguistic complexities of the Levantine/Jordanian street dialect. It adapts a pre-trained Arabic model to hyper-local retail and food delivery (Talabat) data.

## 🧠 The Evolution & Engineering Pipeline

This project evolved from a baseline neural network into a highly optimized, context-aware engine.

### Phase 1: Data Engineering & Baseline (v1)
1. **Data Collection:** Built a custom Python scraper to extract **30,000+ live customer reviews** and ratings directly from regional Talabat restaurant pages to capture real-world slang, misspellings, and emojis.
2. **Baseline Deep Learning:** Initially fine-tuned `aubmindlab/bert-base-arabertv02-twitter` to establish a performance baseline.
3. **Experiment Tracking:** Utilized **MLflow** to log training loops, hyperparameter tuning, and evaluation metrics.

### Phase 2: JorSenti-LoRA Architecture (v2)
1. **The "Scalpel" Strategy (Weighted Loss):** Standard datasets for food delivery are heavily skewed toward Positive reviews. To prevent the model from ignoring the **Neutral** class, we engineered a custom Weighted Cross-Entropy Loss function (`Penalty Ratios: [Negative: 1.2, Neutral: 3.0, Positive: 0.8]`). This gives the rare Neutral class more weight during training.
2. **PEFT / LoRA Efficiency:** Instead of full fine-tuning, we utilized Low-Rank Adaptation (LoRA) on the **UBC-NLP/MARBERTv2** foundational base. Less than 1% of the total parameters were trained, allowing for seamless local training on a consumer-grade NVIDIA RTX 4050 GPU.
3. **Context-Aware Augmentation:** We identified an attention mechanism failure regarding temperature-sensitive items (the "Ice Cream vs. Pizza" bug). Baseline models flagged the word "بارد" (Cold) as universally Negative. We injected **500+ targeted synthetic rows** to retrain the model's semantic routing.

## 🚀 Performance Metrics

Results on the 20% test split (6,004 reviews), from the classification report saved in [`train_v2_lora.ipynb`](jorsenti_lora_v2/train_v2_lora.ipynb):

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

### Case Study 1: The "Reverse Meaning" Jordanian Slang
In Jordanian street slang, words that literally translate to violence, destruction, or negativity are actually used as high-tier compliments. Standard translation and base NLP models grade these as strictly Negative.
* **The Test:** `يا زلمة الشاورما سفاحة، يسعد دين المطعم` (Literal: "The shawarma is a serial killer...")
* **The Test:** `البرجر قطاعة، اشي فاخر على الآخر` (Literal: "The burger is a cutting machine...")
* **The Result:** JorSenti-LoRA successfully maps the Ammani semantic context, scoring all of them with High Positive Confidence.

<h1>Reverse Meaning Slang 1</h1> <img width="1907" height="813" alt="image" src="https://github.com/user-attachments/assets/e7dedb55-c62a-4185-8dd8-0476f565beb0" />

<h1>Reverse Meaning Slang 2</h1><img width="1919" height="865" alt="Screenshot 2026-04-08 174856" src="https://github.com/user-attachments/assets/5696be00-34be-42b7-a8a1-e067e67c99d2" />

### Case Study 2: The "Cold Context" Validation
Proof that our targeted data augmentation successfully rewired the model's understanding of temperature modifiers.
* **Negative Context:** `البطاطا باردة ومجلدة مش راضية تتاكل` (Cold and frozen fries) ➡️ **Negative** 🔴
* **Positive Context:** `عصير برتقال بارد يسرح عالقلب` (Cold orange juice) ➡️ **Positive** 🟢
* **Positive Context:** `البوظة وصلت باردة وبتجنن` (Cold ice cream) ➡️ **Positive** 🟢

<h1>Cold Fries</h1> <img width="1919" height="869" alt="image" src="https://github.com/user-attachments/assets/3ddbebac-7683-4536-8350-26f798286bbb" />

<h1>Cold Juice</h1><img width="1918" height="824" alt="image" src="https://github.com/user-attachments/assets/c2381cd5-3b02-4a03-87d2-d69c80a5cf9d" />

<h1>Cold Ice Cream</h1><img width="1919" height="871" alt="Screenshot 2026-04-08 173218" src="https://github.com/user-attachments/assets/7977fc7a-4225-40d7-afe1-8af41b8c4836" />

### Case Study 3: The "Jordanian Shrug" (Neutral Class)
Neutral reviews are the hardest class for this model. These are two hand-picked, middle-ground reviews that it gets right.
* **The Test:** `التوصيل نص نص بس الاكل زاكي` (The delivery is fine but the food was delicious).
* **The Test:** `الاكل منيح بس السعر غالي شوي وما بشبع` (Food is good but expensive and not filling).
* **The Result:** Both are classified as Neutral. These examples are not typical: on the full test set, neutral recall is only 10%.

<h1>Neutral Example 1</h1><img width="1919" height="874" alt="Screenshot 2026-04-08 174447" src="https://github.com/user-attachments/assets/3662ee57-bd85-4c0d-845f-c20330080f4b" />

<h1>Neutral Example 2</h1><img width="1919" height="876" alt="Screenshot 2026-04-08 174344" src="https://github.com/user-attachments/assets/e46cf8c9-844b-4e5d-a785-fc3725f084db" />

---

## 💻 How to Run Locally

You can launch the live comparison dashboard on your local machine using either Docker or a standard Python environment. Ensure the `talabat_augmented_scalpel` weights folder is present in your active directory.

### Option A: Standard Python (Conda Recommended)
```bash
# 1. Clone the repository
git clone [https://github.com/YOUR-USERNAME/talabat-sentiment-analysis.git](https://github.com/YOUR-USERNAME/talabat-sentiment-analysis.git)
cd talabat-sentiment-analysis

# 2. Create and activate a fresh environment
conda create -n torch_env python=3.10
conda activate torch_env

# 3. Install dependencies & Launch
pip install -r requirements.txt
python -m streamlit run app.py
```
## Author

**Abdullah AlJafari** — AI Student at JUST, Jordan
AI & ML Engineer | Computer Vision | NLP | MLOps

[![GitHub](https://img.shields.io/badge/GitHub-DRAGOX7-black)](https://github.com/DRAGOX7)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/abdullah-aljafari-a32100352/)

---

## License

MIT License — see [LICENSE](LICENSE) for details.

