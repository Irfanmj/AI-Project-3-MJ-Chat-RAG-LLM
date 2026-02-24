from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from vector_store import VectorStore
import numpy as np

# load embedding model
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# load generator model
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

# load stored knowledge
store = VectorStore()
store.load()


def search(question,top_k=3):

    query_vector = embedder.encode([question])

    results = store.search(query_vector, top_k)

    return " ".join(results)


def generate_answer(prompt):

    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def ask_question(question):
    # search using the provided store
    context = search(question)
    prompt = f"""
Answer the question based only on the context below.

Context:
{context}

Question:
{question}
"""
    return generate_answer(prompt)