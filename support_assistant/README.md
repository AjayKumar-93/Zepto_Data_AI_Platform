# Zepto Support Assistant

## Overview

This module implements a Retrieval-Augmented Generation (RAG) support assistant for Zepto policies using LangGraph, ChromaDB, Sentence Transformers, and FastAPI.

---

## Project Structure

```
support_assistant/
│
├── docs/
├── ingest.py
├── graph.py
├── models.py
├── prompt.py
├── main.py
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Build Embeddings

```bash
python ingest.py
```

---

## Run FastAPI

```bash
python main.py
```

or

```bash
uvicorn main:app --reload
```

---

## Test API

Open:

```
http://127.0.0.1:8000/docs
```

---

## Example Request

```json
{
  "query": "What is the delivery policy?"
}
```

Example Response

```json
{
  "answer": "Based on the retrieved context: Zepto delivers grocery and household essentials...",
  "sources": [
    "doc_01"
  ],
  "confidence": 1.0
}
```

---

## General Question Example

Request

```json
{
  "query": "Who won the cricket match?"
}
```

Response

```json
{
  "answer": "I can only answer questions about Zepto policies right now.",
  "sources": [],
  "confidence": 1.0
}
```

---

# Architecture

### Ingestion

Loads all 8 Zepto policy documents.

### Embedding

Embeddings are generated using SentenceTransformer (all-MiniLM-L6-v2).

### Storage

Embeddings are stored inside ChromaDB.

### Retrieval

LangGraph retrieves the Top-3 relevant policy documents.

### Generation

If MOCK_LLM=1, a deterministic mock response is generated from the retrieved context.

If MOCK_LLM=0, the project can be extended to use a real LLM.

---

## Docker

Build

```bash
docker build -t zepto-support .
```

Run

```bash
docker run -p 8000:8000 zepto-support
```

---

## Technologies

- Python
- FastAPI
- LangGraph
- ChromaDB
- Sentence Transformers
- Pydantic
- Docker
