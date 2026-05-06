"""
run.py — train both Skip-gram and CBOW on Life of Pi

Usage:
    python run.py --text life_of_pi.txt
    python run.py --text life_of_pi.txt --model skipgram --epochs 10
    python run.py --text life_of_pi.txt --model cbow

After training, saved embeddings can be loaded for downstream use.
"""

import argparse
import numpy as np
import torch

from word2vec.data import build_dataset
from word2vec.model import SkipGram, CBOW
from word2vec.train import train
from word2vec.evaluate import evaluate_model, most_similar


def run(text_path, model_type='both', embed_dim=100,
        window=2, n_epochs=5, batch_size=512, lr=0.001):

    models_to_train = ['skipgram', 'cbow'] if model_type == 'both' else [model_type]

    for mtype in models_to_train:
        print(f"\n{'='*50}")
        print(f"Training {mtype.upper()}")
        print(f"{'='*50}\n")

        # Build dataset
        loader, vocab = build_dataset(
            text_path,
            window=window,
            model_type=mtype,
            batch_size=batch_size,
        )

        # Build model
        if mtype == 'skipgram':
            model = SkipGram(vocab.vocab_size, embed_dim)
        else:
            model = CBOW(vocab.vocab_size, embed_dim)

        print(f"\nModel: {mtype} | Vocab: {vocab.vocab_size:,} | "
              f"Embed dim: {embed_dim} | "
              f"Params: {sum(p.numel() for p in model.parameters()):,}\n")

        # Train
        model = train(model, loader, model_type=mtype,
                      n_epochs=n_epochs, lr=lr)

        # Save embeddings
        embeddings = model.get_embeddings()
        save_path = f"{mtype}_embeddings.npy"
        np.save(save_path, embeddings)
        print(f"\nSaved embeddings to {save_path}")

        # Evaluate
        evaluate_model(embeddings, vocab, model_name=mtype.upper())

        # Interactive lookup
        print(f"\nTry some words from Life of Pi:")
        for word in ['pi', 'tiger', 'richard', 'ocean']:
            if word in vocab.word2idx:
                similar = most_similar(word, embeddings, vocab, topn=5)
                print(f"  '{word}': {[w for w, _ in similar]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--text',    default='life_of_pi.txt')
    parser.add_argument('--model',   default='both',
                        choices=['skipgram', 'cbow', 'both'])
    parser.add_argument('--dim',     type=int, default=100)
    parser.add_argument('--window',  type=int, default=2)
    parser.add_argument('--epochs',  type=int, default=5)
    parser.add_argument('--batch',   type=int, default=512)
    parser.add_argument('--lr',      type=float, default=0.001)
    args = parser.parse_args()

    run(
        text_path=args.text,
        model_type=args.model,
        embed_dim=args.dim,
        window=args.window,
        n_epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
    )
