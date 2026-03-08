import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class VectorStore:

    def __init__(self, dimension):
        self.dimension = dimension
        self.vectors = []
        self.texts = []

    # Add new vector + text
    def add(self, text, embedding):
        self.texts.append(text)
        self.vectors.append(embedding)

    # Search most similar vector
    def search(self, query_embedding):

        if len(self.vectors) == 0:
            return None, 0.0

        vectors = np.array(self.vectors)

        similarities = cosine_similarity(
            [query_embedding],
            vectors
        )[0]

        best_index = np.argmax(similarities)
        best_score = similarities[best_index]

        return self.texts[best_index], float(best_score)