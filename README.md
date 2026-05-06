# word2vec

Implementation of both Skip-gram and CBOW Word2Vec (Mikolov et al., 2013) in PyTorch, trained on the text of *Life of Pi*.

Word2Vec learns to represent words as dense vectors such that words with similar meanings end up close together in vector space:

```
most_similar('tiger') → ['animal', 'beast', 'creature', 'wild', 'feared']
most_similar('ocean') → ['sea', 'water', 'vast', 'deep', 'waves']
```

---

## Two architectures

### Skip-gram
Given a center word, predict its surrounding context words.

**Training objective (negative sampling):**

$$L = \log \sigma(v_{context} \cdot v_{center}) + \sum_{k=1}^{K} \log \sigma(-v_{neg_k} \cdot v_{center})$$

Push real (center, context) pairs to have high dot product.
Push random (center, noise) pairs to have low dot product.

### CBOW (Continuous Bag of Words)
Given surrounding context words, predict the center word.

Average the context word embeddings, project to vocab size, apply cross-entropy loss.

**Simpler than Skip-gram. Faster to train. Slightly weaker embeddings on small datasets.**

---

## Key tricks from the paper

**Negative Sampling** — instead of softmax over the full vocabulary (slow), sample k random "wrong" words and train a binary classifier. Implemented in `model.py`.

**Subsampling of frequent words** — randomly discard very common words like "the" and "a" during training. Probability of keeping word w:

$$P(\text{keep}) = \sqrt{\frac{t}{f(w)}}$$

where t=1e-5 and f(w) is word frequency. Implemented in `data.py`.

**Window sampling** — use a random window size each time (1 to max_window), which gives closer words more weight implicitly.

---

## Project structure

```
word2vec/
├── word2vec/
│   ├── data.py       # tokenization, vocabulary, dataset generation
│   ├── model.py      # SkipGram and CBOW PyTorch models
│   ├── train.py      # training loop
│   └── evaluate.py   # nearest neighbors, word analogies
├── run.py            # main script
└── README.md
```

---

## Usage

```bash
pip install torch numpy

# Train both models
python run.py --text life_of_pi.txt

# Train only skip-gram, larger embeddings, more epochs
python run.py --text life_of_pi.txt --model skipgram --dim 200 --epochs 10

# Train only CBOW
python run.py --text life_of_pi.txt --model cbow
```

After training, embeddings are saved as `.npy` files and can be loaded for downstream tasks.

---

## What the embeddings capture

After training on Life of Pi, the model learns relationships specific to the book's themes — survival, religion, animals, the ocean. Words that appear in similar contexts get similar vectors.

This is the foundation of modern NLP: GPT, BERT, and every large language model starts with the same core idea — represent words (or tokens) as learned vectors.

---

## References

- Mikolov et al. (2013) — *Efficient Estimation of Word Representations in Vector Space*
- Mikolov et al. (2013) — *Distributed Representations of Words and Phrases and their Compositionality* (negative sampling)
