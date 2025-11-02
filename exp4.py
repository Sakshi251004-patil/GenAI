# Experiment-4
# NOTE: Requires `pip install gensim numpy`
from gensim.test.utils import common_texts
from gensim.models import Word2Vec
from scipy.spatial.distance import cosine
import numpy as np

# 1. Train a simple Word2Vec model on a small corpus
model = Word2Vec(sentences=common_texts, vector_size=10, window=5, min_count=1, workers=4)
word_a = 'interface'
word_b = 'computer'
word_c = 'interface'

# 2. Get embeddings
if word_a in model.wv and word_b in model.wv:
    vec_a = model.wv[word_a]
    vec_b = model.wv[word_b]

    # 3. Analyze semantic relationships (Cosine Similarity)
    # Cosine distance is 1 - Cosine Similarity. Smaller distance = more similar.
    similarity = 1 - cosine(vec_a, vec_b)
    print(f"Similarity between '{word_a}' and '{word_b}': {similarity:.4f}")
else:
    print("Some words not in vocabulary.")