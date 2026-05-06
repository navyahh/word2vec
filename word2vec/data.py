"""
data.py — text preprocessing and dataset generation

Pipeline:
  raw text → tokens → vocabulary → (center, context) pairs → DataLoader

This file handles everything before the model sees any data.
"""

import re
import random
import numpy as np
from collections import Counter
from torch.utils.data import Dataset, DataLoader


# ------------------------------------------------------------------ #
#  Text cleaning and tokenization                                     #
# ------------------------------------------------------------------ #

def tokenize(text):
    """
    Lowercase and split text into words.
    Strips punctuation, keeps only alphabetic tokens.
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.split()


# ------------------------------------------------------------------ #
#  Vocabulary                                                         #
# ------------------------------------------------------------------ #

class Vocabulary:
    """
    Maps words ↔ integers.

    Also handles subsampling of frequent words — a trick from the
    original paper that improves quality by randomly discarding
    very common words like "the", "a", "of" during training.

    The probability of KEEPING word w is:
      P(keep) = sqrt(t / freq(w))
    where t is a threshold (typically 1e-5) and freq(w) is the
    fraction of total tokens that are w.

    Intuition: "the" appears everywhere but tells you nothing about
    meaning. Discarding it sometimes forces the model to learn from
    more informative context words.
    """

    def __init__(self, tokens, min_count=5, subsample_threshold=1e-5):
        # Count word frequencies
        counts = Counter(tokens)

        # Filter rare words
        counts = {w: c for w, c in counts.items() if c >= min_count}

        # Build word ↔ index mappings
        self.word2idx = {w: i for i, w in enumerate(counts.keys())}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self.counts = counts
        self.vocab_size = len(self.word2idx)

        # Subsampling probabilities
        total = sum(counts.values())
        self.keep_prob = {}
        for w, c in counts.items():
            freq = c / total
            self.keep_prob[w] = min(1.0, np.sqrt(subsample_threshold / freq))

    def subsample(self, tokens):
        """Randomly drop frequent words according to keep_prob."""
        return [t for t in tokens
                if t in self.word2idx and
                random.random() < self.keep_prob[t]]

    def encode(self, tokens):
        """Convert list of words to list of indices, skipping unknowns."""
        return [self.word2idx[t] for t in tokens if t in self.word2idx]

    def __len__(self):
        return self.vocab_size

    def __repr__(self):
        return f"Vocabulary(size={self.vocab_size})"


# ------------------------------------------------------------------ #
#  Skip-gram Dataset                                                  #
# ------------------------------------------------------------------ #

class SkipGramDataset(Dataset):
    """
    Generates (center, context) pairs for Skip-gram training.

    Skip-gram task: given center word, predict context words.

    For the sentence "the cat sat on the mat" with window=2:
      center="sat" → contexts=["the", "cat", "on", "the"]

    Each (center, context) pair becomes one training example.

    Also generates NEGATIVE SAMPLES — random words that are NOT
    the actual context. The model must learn to score real contexts
    high and random words low.

    Negative sampling loss (from the paper):
      L = log σ(v_context · v_center)
        + Σ_k log σ(-v_negative_k · v_center)

    This is much faster than softmax over the full vocabulary.
    """

    def __init__(self, token_ids, vocab_size, window=2, n_negatives=5):
        self.pairs = []
        self.vocab_size = vocab_size
        self.n_negatives = n_negatives

        # Slide a window over the token sequence
        for i, center in enumerate(token_ids):
            # Random window size (paper uses random window up to max)
            w = random.randint(1, window)
            left  = max(0, i - w)
            right = min(len(token_ids), i + w + 1)

            for j in range(left, right):
                if j != i:
                    self.pairs.append((center, token_ids[j]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        center, context = self.pairs[idx]
        # Sample k random negative words (uniform over vocab)
        negatives = [random.randint(0, self.vocab_size - 1)
                     for _ in range(self.n_negatives)]
        import torch
        return center, context, torch.tensor(negatives, dtype=torch.long)


# ------------------------------------------------------------------ #
#  CBOW Dataset                                                       #
# ------------------------------------------------------------------ #

class CBOWDataset(Dataset):
    """
    Generates (context_words, center) pairs for CBOW training.

    CBOW task: given surrounding context words, predict the center word.
    This is the inverse of Skip-gram.

    For "the cat sat on the mat" with window=2:
      contexts=["the", "cat", "on", "the"] → center="sat"
    """

    def __init__(self, token_ids, window=2):
        self.pairs = []

        for i in range(window, len(token_ids) - window):
            context = (token_ids[i - window:i] +
                       token_ids[i + 1:i + window + 1])
            center = token_ids[i]
            self.pairs.append((context, center))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        import torch
        context, center = self.pairs[idx]
        return torch.tensor(context, dtype=torch.long), torch.tensor(center, dtype=torch.long)


# ------------------------------------------------------------------ #
#  Build everything from a text file                                  #
# ------------------------------------------------------------------ #

def load_text(filepath):
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def build_dataset(filepath, window=2, n_negatives=5, min_count=5,
                  model_type='skipgram', batch_size=512):
    """
    Full pipeline: text file → DataLoader ready to train on.

    Returns: (dataloader, vocab)
    """
    print(f"Loading {filepath}...")
    text = load_text(filepath)
    tokens = tokenize(text)
    print(f"  Raw tokens: {len(tokens):,}")

    vocab = Vocabulary(tokens, min_count=min_count)
    print(f"  Vocabulary size: {vocab.vocab_size:,}")

    # Subsample frequent words
    tokens = vocab.subsample(tokens)
    token_ids = vocab.encode(tokens)
    print(f"  Tokens after subsampling: {len(token_ids):,}")

    if model_type == 'skipgram':
        dataset = SkipGramDataset(token_ids, vocab.vocab_size,
                                   window=window, n_negatives=n_negatives)
        print(f"  Skip-gram pairs: {len(dataset):,}")
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    elif model_type == 'cbow':
        dataset = CBOWDataset(token_ids, window=window)
        print(f"  CBOW pairs: {len(dataset):,}")
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return loader, vocab
