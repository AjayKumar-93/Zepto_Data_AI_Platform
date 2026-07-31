import os
import chromadb

from typing import TypedDict, List
from sentence_transformers import SentenceTransformer

from langgraph.graph import StateGraph, END

from models import ResponseModel

# -----------------------------
# Configuration
# -----------------------------

MOCK_LLM = os.getenv("MOCK_LLM", "1")

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("zepto_policies")

model = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# State
# -----------------------------

class GraphState(TypedDict):
    query: str
    intent: str
    answer: str
    sources: List[str]
    confidence: float


# -----------------------------
# Node 1
# classify_intent
# -----------------------------

def classify_intent(state: GraphState):

    query = state["query"].lower()

    keywords = [
        "delivery",
        "return",
        "refund",
        "membership",
        "tracking",
        "cancel",
        "gift card",
        "support hours"
    ]

    if any(k in query for k in keywords):
        state["intent"] = "policy_question"
    else:
        state["intent"] = "general_question"

    return state


# -----------------------------
# Node 2
# retrieve_and_answer
# -----------------------------

def retrieve_and_answer(state: GraphState):

    query_embedding = model.encode([state["query"]]).tolist()

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    docs = result["documents"][0]
    ids = result["ids"][0]

    top_chunk = docs[0][:200]

    if MOCK_LLM == "1":
        answer = f"Based on the retrieved context: {top_chunk}"
    else:
        answer = f"Based on the retrieved context: {top_chunk}"

    state["answer"] = answer
    state["sources"] = ids
    state["confidence"] = 1.0

    return state


# -----------------------------
# Node 3
# direct_answer
# -----------------------------

def direct_answer(state: GraphState):

    if MOCK_LLM == "1":
        state["answer"] = "I can only answer questions about Zepto policies right now."
    else:
        state["answer"] = "I can only answer questions about Zepto policies right now."

    state["sources"] = []
    state["confidence"] = 1.0

    return state


# -----------------------------
# Routing
# -----------------------------

def router(state: GraphState):

    if state["intent"] == "policy_question":
        return "retrieve"

    return "direct"


# -----------------------------
# Build Graph
# -----------------------------

workflow = StateGraph(GraphState)

workflow.add_node("classify", classify_intent)
workflow.add_node("retrieve", retrieve_and_answer)
workflow.add_node("direct", direct_answer)

workflow.set_entry_point("classify")

workflow.add_conditional_edges(
    "classify",
    router,
    {
        "retrieve": "retrieve",
        "direct": "direct"
    }
)

workflow.add_edge("retrieve", END)
workflow.add_edge("direct", END)

graph = workflow.compile()


# -----------------------------
# Helper Function
# -----------------------------

def ask_question(question: str):

    result = graph.invoke(
        {
            "query": question,
            "intent": "",
            "answer": "",
            "sources": [],
            "confidence": 0.0
        }
    )

    return ResponseModel(
        answer=result["answer"],
        sources=result["sources"],
        confidence=result["confidence"]
    )