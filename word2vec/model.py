"""
model.py — Skip-gram and CBOW models in PyTorch

Both models are architecturally simple — the key is the embedding layer.

nn.Embedding is just a lookup table: a matrix of shape (vocab_size, embed_dim).
Each row is a word vector. To get the vector for word i, you just index row i.
This is identical to a Linear layer with a one-hot input — but much faster
since we never actually construct the one-hot vector.

PyTorch note: this is your first PyTorch file. Comparisons to mininet:
  torch.nn.Module  →  our Module base class
  torch.nn.Embedding  →  a Linear layer but for integer indices
  model.parameters()  →  same API as our mininet
  loss.backward()  →  same as our .backward()
  optimizer.step()  →  same as our Adam.step()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGram(nn.Module):
    """
    Skip-gram with negative sampling.

    Architecture:
      - embedding_in  : (vocab_size, embed_dim) — the "input" embeddings
      - embedding_out : (vocab_size, embed_dim) — the "output" embeddings

    The paper uses two separate embedding matrices. After training,
    you typically use embedding_in as your final word vectors.

    Training objective (negative sampling):
      Maximize: log σ(v_out[context] · v_in[center])
               + Σ_k log σ(-v_out[neg_k] · v_in[center])

    Equivalently, minimize the negative of that:
      L = -log σ(pos_score) - Σ_k log σ(-neg_score_k)

    Where σ is the sigmoid function: σ(x) = 1 / (1 + e^{-x})

    Intuition: push the dot product of real (center, context) pairs
    toward +∞, and fake (center, random) pairs toward -∞.
    """

    def __init__(self, vocab_size, embed_dim=100):
        super().__init__()
        self.embedding_in  = nn.Embedding(vocab_size, embed_dim)
        self.embedding_out = nn.Embedding(vocab_size, embed_dim)

        # Initialize small — standard practice
        nn.init.uniform_(self.embedding_in.weight,  -0.1, 0.1)
        nn.init.constant_(self.embedding_out.weight, 0.0)

    def forward(self, center, context, negatives):
        """
        center    : (batch,)       — center word indices
        context   : (batch,)       — true context word indices
        negatives : (batch, k)     — k negative sample indices

        Returns scalar loss.
        """
        # Look up vectors
        v_center  = self.embedding_in(center)               # (batch, embed_dim)
        v_context = self.embedding_out(context)             # (batch, embed_dim)
        v_neg     = self.embedding_out(negatives)           # (batch, k, embed_dim)

        # Positive score: dot product of center and true context
        # (batch, embed_dim) element-wise * (batch, embed_dim) → sum → (batch,)
        pos_score = (v_center * v_context).sum(dim=1)       # (batch,)
        pos_loss  = F.logsigmoid(pos_score)                 # log σ(score)

        # Negative score: dot product of center and each negative
        # v_center unsqueezed: (batch, 1, embed_dim)
        # v_neg:               (batch, k, embed_dim)
        # bmm gives:           (batch, k)
        neg_score = torch.bmm(v_neg, v_center.unsqueeze(2)).squeeze(2)
        neg_loss  = F.logsigmoid(-neg_score).sum(dim=1)    # sum over k negatives

        # Minimize negative of sum (we want to maximize both terms)
        return -(pos_loss + neg_loss).mean()

    def get_embeddings(self):
        """Return the learned word vectors as a numpy array."""
        return self.embedding_in.weight.detach().numpy()


class CBOW(nn.Module):
    """
    Continuous Bag of Words.

    Architecture:
      - embedding : (vocab_size, embed_dim) — one embedding matrix
      - linear    : (embed_dim, vocab_size) — output projection

    Given context words [w1, w2, w3, w4], compute their mean embedding,
    then project to vocab_size scores and use cross-entropy loss to predict
    the center word.

    This is simpler than Skip-gram and trains faster but usually gives
    slightly worse embeddings on small datasets.
    """

    def __init__(self, vocab_size, embed_dim=100):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.linear    = nn.Linear(embed_dim, vocab_size)

        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

    def forward(self, context, center=None):
        """
        context : (batch, 2*window) — context word indices
        center  : (batch,) — true center word indices (None at inference)

        Returns loss if center provided, else logits.
        """
        # Mean of context embeddings — the "bag of words" part
        embeds = self.embedding(context)        # (batch, 2*window, embed_dim)
        mean_embed = embeds.mean(dim=1)         # (batch, embed_dim)

        logits = self.linear(mean_embed)        # (batch, vocab_size)

        if center is not None:
            return F.cross_entropy(logits, center)

        return logits

    def get_embeddings(self):
        return self.embedding.weight.detach().numpy()
