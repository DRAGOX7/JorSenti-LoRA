# 🍔 Context-Aware Sentiment Analysis of Levantine Arabic Delivery Reviews

[![Live Demo](https://img.shields.io/badge/Live_Demo-Azure_App_Service-0078D4?style=for-the-badge&logo=microsoft-azure)](https://talabat-ai-abdullah.azurewebsites.net)
[![Python](https://img.shields.io/badge/Python-3.9-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)]()
[![Docker](https://img.shields.io/badge/Docker-Optimized-2496ED?style=for-the-badge&logo=docker&logoColor=white)]()

An end-to-end MLOps pipeline and web application that classifies dialect-heavy Levantine Arabic food delivery reviews into Positive, Neutral, and Negative sentiments. This project fine-tunes a state-of-the-art Transformer model to solve the complex contextual bias of Arabic adjectives (e.g., understanding that "cold" is a negative complaint for a burger, but a positive compliment for a soda).

## 🚀 Live Web Application

The model is containerized and currently hosted live on Microsoft Azure.
**[Click here to test the AraBERT Neural Network](https://talabat-ai-abdullah.azurewebsites.net)**

## 🧠 The Architecture & MLOps Pipeline

This project moves beyond standard Jupyter Notebooks, implementing a full production-ready architecture:

1. **Data Collection:** Built a custom Python scraper to extract 30,000+ live customer reviews and ratings directly from regional Talabat restaurant pages to capture real-world slang and emojis.
2. **Deep Learning (AraBERT):** Fine-tuned `aubmindlab/bert-base-arabertv02-twitter` using PyTorch to capture sequential linguistic context and nuances of the Levantine dialect.
3. **Experiment Tracking:** Utilized **MLflow** to log training loops, hyperparameter tuning, and evaluation metrics (Accuracy, F1-Score).
4. **Container Optimization:** Engineered a highly-optimized **Docker** image. Through strict `.dockerignore` enforcement and CPU-only PyTorch layer caching, the container footprint was successfully reduced by 80% (from 15.07 GB down to 3.3 GB).
5. **Cloud Deployment:** Pushed the optimized container to an Azure Container Registry and deployed it to a Linux Azure App Service for global, real-time accessibility via a **Streamlit** frontend.

## 🛠️ Tech Stack

- **Machine Learning:** PyTorch, Transformers (Hugging Face), Scikit-Learn, Pandas
- **Tracking & Ops:** MLflow, Docker
- **Deployment:** Microsoft Azure (Container Registry, App Service), Streamlit
- **Language:** Python 3.9

## 💻 Running the Application Locally

If you want to pull this repository and run the AI model on your local machine, ensure you have Docker Desktop installed and run the following commands:

```bash
# 1. Clone the repository
git clone [https://github.com/YOUR-USERNAME/talabat-sentiment-analysis.git](https://github.com/YOUR-USERNAME/talabat-sentiment-analysis.git)
cd talabat-sentiment-analysis

# 2. Build the optimized Docker container
docker build --no-cache -t talabat-sentiment-app .

# 3. Boot the local server
docker run -p 8501:8501 talabat-sentiment-app
```
