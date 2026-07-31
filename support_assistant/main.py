from fastapi import FastAPI
from models import QueryModel, ResponseModel
from graph import ask_question

app = FastAPI(
    title="Zepto Support Assistant",
    description="RAG-based Zepto Policy Support Assistant",
    version="1.0"
)


@app.get("/")
def home():
    return {
        "message": "Zepto Support Assistant is Running"
    }


@app.post("/ask", response_model=ResponseModel)
def ask(request: QueryModel):
    return ask_question(request.query)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )