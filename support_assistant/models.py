from pydantic import BaseModel
from typing import List


class QueryModel(BaseModel):
    query: str


class ResponseModel(BaseModel):
    answer: str
    sources: List[str]
    confidence: float