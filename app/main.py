from fastapi import FastAPI
from pydantic import BaseModel
from faq_engine import get_best_answer

app = FastAPI()

class Query(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "FAQ Chatbot API Running"}

@app.post("/chat")
def chat(query: Query):
    response = get_best_answer(query.question)
    return response