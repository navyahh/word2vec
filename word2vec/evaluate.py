"""
evaluate.py — inspect the learned word embeddings

After training, the weights ARE the word vectors.
These functions let you poke around and see what the model learned.
"""

import numpy as np


def cosine_similarity(a, b):
    """
    Cosine similarity between two vectors.

      cos(θ) = (a · b) / (|a| |b|)

    Returns 1 if vectors are identical, -1 if opposite, 0 if orthogonal.
    This is the standard measure of word vector similarity.
    """
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def most_similar(word, embeddings, vocab, topn=10):
    """
    Find the topn most similar words to a given word.

    Computes cosine similarity between the word's vector and every
    other word vector, returns the closest ones.
    """
    if word not in vocab.word2idx:
        print(f"'{word}' not in vocabulary")
        return []

    idx = vocab.word2idx[word]
    vec = embeddings[idx]

    # Cosine similarity to every word
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    sims = normed @ (vec / (np.linalg.norm(vec) + 1e-8))

    # Sort by similarity, skip the word itself
    top_indices = np.argsort(-sims)
    results = []
    for i in top_indices:
        if i != idx:
            results.append((vocab.idx2word[i], sims[i]))
        if len(results) == topn:
            break

    return results


def analogy(word_a, word_b, word_c, embeddings, vocab, topn=5):
    """
    Solve analogies of the form: a is to b as c is to ?

    Classic example: king - man + woman ≈ queen

    Method: compute v_b - v_a + v_c, find nearest neighbors.
    This works because the embedding space captures semantic relationships
    as consistent vector offsets.
    """
    for w in [word_a, word_b, word_c]:
        if w not in vocab.word2idx:
            print(f"'{w}' not in vocabulary")
            return []

    va = embeddings[vocab.word2idx[word_a]]
    vb = embeddings[vocab.word2idx[word_b]]
    vc = embeddings[vocab.word2idx[word_c]]

    target = vb - va + vc

    # Find nearest neighbors to target vector
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    target_norm = target / (np.linalg.norm(target) + 1e-8)
    sims = normed @ target_norm

    # Skip the three input words
    exclude = {vocab.word2idx[w] for w in [word_a, word_b, word_c]}
    top_indices = np.argsort(-sims)

    results = []
    for i in top_indices:
        if i not in exclude:
            results.append((vocab.idx2word[i], sims[i]))
        if len(results) == topn:
            break

    return results


def evaluate_model(embeddings, vocab, model_name=""):
    """Run a standard set of similarity checks."""
    print(f"\n{'='*50}")
    print(f"Evaluation: {model_name}")
    print(f"{'='*50}")

    # Pick a few interesting words from the vocab and find neighbors
    test_words = ['pi', 'tiger', 'ocean', 'god', 'father',
                  'life', 'ship', 'india', 'fear', 'animal']

    for word in test_words:
        if word in vocab.word2idx:
            similar = most_similar(word, embeddings, vocab, topn=5)
            words = [f"{w} ({s:.3f})" for w, s in similar]
            print(f"\n  '{word}' → {', '.join(words)}")
