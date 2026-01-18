from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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

loader = DocumentLoader()
docs = loader.load("data/knowledge.txt")

vector_store = VectorStore().create(docs)
rag = RAGPipeline(vector_store)

@app.post("/ask")
def ask_question(data: dict):
    question = data.get("question")
    answer = rag.ask(question)
    return {"answer": answer}
