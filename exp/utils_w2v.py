import numpy as np
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin

class W2V(BaseEstimator, TransformerMixin):
    def __init__(self, sg=0):   # 0=CBOW, 1=Skip-gram
        self.sg = sg

    def fit(self, X, y=None):
        sentences = [x.split() for x in X]
        self.model = Word2Vec(
            sentences,
            vector_size=100,
            window=5,
            min_count=2,
            sg=self.sg,
            workers=4,
            epochs=5
        )
        return self

    def transform(self, X):
        vectors = []
        for text in X:
            words = [self.model.wv[w] for w in text.split() if w in self.model.wv]
            vectors.append(np.mean(words, axis=0) if words else np.zeros(100))
        return np.array(vectors)
