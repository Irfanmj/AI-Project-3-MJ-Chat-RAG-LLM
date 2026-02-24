from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from rag import ask_question
from pdf_loader import load_pdf
from chunker import split_text  
from embed import embed_texts
from vector_store import VectorStore
from fastapi import UploadFile


app = FastAPI()

# Serve static files (CSS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates
templates = Jinja2Templates(directory="templates")


class QuestionRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/ask")
def ask(data: QuestionRequest):
    answer = ask_question(data.question)
    return {"answer": answer}

@app.post("/ask_pdf")
def ask_pdf(file: UploadFile, question: str):
    text = load_pdf(file.file)
    chunks = split_text(text)
    embeddings = embed_texts(chunks)
    store = VectorStore()
    store.add(chunks, embeddings)
    answer = ask_question(question, store)
    return {"answer": answer}
