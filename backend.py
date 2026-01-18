from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag.document_loader import DocumentLoader
from rag.vector_store import VectorStore
from rag.rag_pipeline import RAGPipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    question: str

loader = DocumentLoader()
docs = loader.load("data/knowledge.txt")

vector_store = VectorStore().create(docs)
rag = RAGPipeline(vector_store)

@app.post("/ask")
def ask_question(data: QuestionRequest):
    answer = rag.ask(data.question)
    return {"answer": answer}
