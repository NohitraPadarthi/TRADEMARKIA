import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SemanticCache:

    def __init__(self, threshold=0.85):
        self.cache = {}
        self.threshold = threshold
        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, query_embedding):

        best_match = None
        best_score = 0

        for query, data in self.cache.items():

            score = cosine_similarity(
                [query_embedding],
                [data["embedding"]]
            )[0][0]

            if score > best_score:
                best_score = score
                best_match = query

        if best_score >= self.threshold:
            self.hit_count += 1
            return True, best_match, best_score, self.cache[best_match]

        self.miss_count += 1
        return False, None, best_score, None


    def store(self, query, embedding, result, cluster):

        self.cache[query] = {
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        }


    def stats(self):

        total_entries = len(self.cache)

        total_requests = self.hit_count + self.miss_count

        hit_rate = 0
        if total_requests > 0:
            hit_rate = self.hit_count / total_requests

        return {
            "total_entries": total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }


    def clear(self):

        self.cache = {}
        self.hit_count = 0
        self.miss_count = 0