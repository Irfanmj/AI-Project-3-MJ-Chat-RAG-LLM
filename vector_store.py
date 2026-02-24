import numpy as np
import pickle


class VectorStore:

    def __init__(self):
        self.texts = []
        self.vectors = None


    def add(self, texts, embeddings):

        self.texts.extend(texts)

        if self.vectors is None:
            self.vectors = embeddings
        else:
            self.vectors = np.vstack([self.vectors, embeddings])


    def save(self, path="vector_store.pkl"):

        with open(path, "wb") as f:
            pickle.dump((self.texts, self.vectors), f)


    def load(self, path="vector_store.pkl"):

        with open(path, "rb") as f:
            self.texts, self.vectors = pickle.load(f)


    def search(self, query_vector, top_k=3):

        scores = np.dot(self.vectors, query_vector.T).flatten()
        indices = np.argsort(scores)[::-1][:top_k]

        return [self.texts[i] for i in indices]