# Zepto Data & AI Platform

## Project Overview

This repository contains three modules completed as part of the Zepto Data & AI Platform project.

The project demonstrates end-to-end Data Engineering, Machine Learning, and Generative AI concepts using Python.

---

# Repository Structure

```
Zepto_Data_AI_Platform/

├── data_pipeline/
├── analytics/
├── support_assistant/
└── README.md
```

---

# Module 1 – Data Pipeline

## Objective

Build a complete data pipeline by collecting book information, storing it in SQLite, and performing SQL analysis.

## Features

* Web scraping using BeautifulSoup
* Data cleaning
* CSV generation
* SQLite database creation
* SQL Queries
* SQL JOIN operations
* Pandas merge verification

## Technologies

* Python
* BeautifulSoup
* Requests
* SQLite
* Pandas

---

# Module 2 – Analytics Pipeline

## Objective

Perform complete Exploratory Data Analysis (EDA) and Machine Learning using the Titanic dataset.

## Features

### Exploratory Data Analysis

* Dataset profiling
* Missing value analysis
* Missing value handling
* Outlier detection using IQR
* Histogram
* Box Plot
* Correlation Heatmap
* Survival Analysis
* Standardization

### Machine Learning

* Logistic Regression
* Decision Tree
* Random Forest

### Model Evaluation

* Accuracy
* Precision
* Recall
* F1 Score
* ROC Curve
* AUC Score
* Confusion Matrix

### Advanced Techniques

* SMOTE
* Class Weight Balancing
* GridSearchCV
* Random Forest Hyperparameter Tuning
* OOB Score

### Regression

* Linear Regression
* MAE
* RMSE
* R² Score
* Adjusted R²
* Residual Plot

### Deployment Files

* Saved Pipeline using Joblib
* Prediction Script

## Technologies

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Imbalanced-Learn
* Joblib

---

# Module 3 – Support Assistant (RAG)

## Objective

Build a Retrieval-Augmented Generation (RAG) based customer support assistant for Zepto.

## Features

* Document Ingestion
* Local Embeddings using Sentence Transformers
* ChromaDB Vector Database
* LangGraph Workflow
* Intent Classification
* Context Retrieval
* FastAPI REST API
* JSON Response using Pydantic
* Docker Support

## Workflow

```
Documents
      │
      ▼
Embeddings
      │
      ▼
ChromaDB
      │
      ▼
LangGraph
      │
      ▼
Retrieve Context
      │
      ▼
Generate Response
      │
      ▼
FastAPI
```

## Technologies

* Python
* FastAPI
* LangGraph
* ChromaDB
* Sentence Transformers
* Pydantic
* Docker

---

# Installation

Clone the repository

```bash
git clone https://github.com/AjayKumar-93/Zepto_Data_AI_Platform.git
```

Move into the project

```bash
cd Zepto_Data_AI_Platform
```

---

# Running Module 1

```bash
cd data_pipeline

python scraper.py

python database.py

python queries.py
```

---

# Running Module 2

```bash
cd analytics

python 01_eda.py

python 02_modeling.py

python predict.py
```

---

# Running Module 3

Install dependencies

```bash
pip install -r requirements.txt
```

Generate embeddings

```bash
python ingest.py
```

Start the API

```bash
python main.py
```

or

```bash
uvicorn main:app --reload
```

Open

```
http://127.0.0.1:8000/docs
```

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* SQLite
* BeautifulSoup
* Requests
* Scikit-Learn
* Imbalanced-Learn
* Joblib
* FastAPI
* LangGraph
* ChromaDB
* Sentence Transformers
* Docker

---

# Author

**Ajay Kumar**

B.Tech – Computer Science and Engineering (AI)

Vel Tech Rangarajan Dr. Sagunthala R&D Institute of Science and Technology

GitHub

https://github.com/AjayKumar-93

---

# Repository

https://github.com/AjayKumar-93/Zepto_Data_AI_Platform

---

# Conclusion

This project demonstrates practical implementation of Data Engineering, Machine Learning, and Generative AI concepts through three integrated modules. It includes data collection, preprocessing, predictive modeling, and a Retrieval-Augmented Generation (RAG) based support assistant, providing an end-to-end AI application workflow.
