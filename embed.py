from sentence_transformers import SentenceTransformer

# load embedding model once
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed_texts(text_chunks):

    embeddings = model.encode(text_chunks)

    return embeddings
