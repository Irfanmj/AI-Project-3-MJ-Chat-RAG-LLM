from pdf_loader import load_pdf
from chunker import split_text
from embed import embed_texts
from vector_store import VectorStore


pdf_path = "sample.pdf"

print("Loading PDF...")
text = load_pdf(pdf_path)

print("Chunking text...")
chunks = split_text(text)

print("Embedding chunks...")
embeddings = embed_texts(chunks)

print("Storing vectors...")
store = VectorStore()
store.add(chunks, embeddings)

print("Saving database...")
store.save()

print("Done. Knowledge base ready.")