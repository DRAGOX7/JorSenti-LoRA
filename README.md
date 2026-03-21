# 🍔 Talabat Sentiment Analyzer: Context-Aware NLP for Levantine Arabic

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B.svg)

## 📌 Project Overview

Automating customer feedback analysis for regional food delivery platforms is incredibly challenging due to heavy reliance on dialect, slang, and emojis. Furthermore, standard algorithms struggle with contextual food descriptors (e.g., "cold" is negative for a burger, but positive for ice cream).

This project tackles these challenges by fine-tuning a State-of-the-Art **AraBERT Transformer** to accurately classify Levantine Arabic delivery reviews into Positive, Neutral, and Negative sentiments.

## ⚙️ Methodology & Tech Stack

1. **Data Collection:** Custom-scraped 30,000 recent reviews directly from Talabat restaurant pages to ensure real-world slang accuracy.
2. **Baseline Modeling:** Established a baseline using traditional `Logistic Regression + TF-IDF` (F1-Score: 0.75).
3. **Deep Learning Upgrade:** Migrated to Neural Networks by fine-tuning `aubmindlab/bert-base-arabertv02-twitter` using **PyTorch** and Hugging Face.
4. **Data-Centric AI (Targeted Augmentation):** Discovered a heavy statistical bias where the model flagged cold desserts as negative. Engineered a fix by generating and injecting 300 synthetic "Cold & Positive" reviews to remap the Transformer's attention mechanism.
5. **Experiment Tracking:** Used **MLflow** to locally log parameters, architectures, and metrics across all runs.
6. **Deployment:** Wrapped the final inference model in a local **Streamlit** web application for real-time user testing.

## 📊 Results & Performance

By scaling the dataset and moving to a contextual Transformer architecture, the model achieved a massive performance jump, officially tracking a production-grade F1-Score.

| Model Architecture             | Dataset Size | Accuracy  | F1-Score  |
| :----------------------------- | :----------- | :-------- | :-------- |
| Logistic Regression (Baseline) | 5,000        | 0.790     | 0.750     |
| AraBERT (V1)                   | 30,000       | 0.929     | 0.923     |
| **AraBERT (Augmented Final)**  | **29,516**   | **0.958** | **0.956** |

## 🚀 How to Run Locally

### 1. Clone the Repository

```bash
git clone [https://github.com/DRAGOX7/talabat-sentiment-analysis.git](https://github.com/DRAGOX7/talabat-sentiment-analysis.git)
cd talabat-sentiment-analysis
```
