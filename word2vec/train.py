"""
train.py — training loop for Skip-gram and CBOW

Identical structure to mininet's train_mnist.py:
  for each batch:
    1. forward pass
    2. compute loss
    3. backward
    4. optimizer step
"""

import torch
import torch.optim as optim
import numpy as np


def train(model, dataloader, model_type='skipgram',
          n_epochs=5, lr=0.001, device='cpu'):
    """
    Train a Skip-gram or CBOW model.

    Returns the trained model.
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(dataloader):

            if model_type == 'skipgram':
                center, context, negatives = batch
                center    = center.to(device)
                context   = context.to(device)
                negatives = negatives.to(device)
                loss = model(center, context, negatives)

            elif model_type == 'cbow':
                context, center = batch
                context = context.to(device)
                center  = center.to(device)
                loss = model(context, center)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

            if batch_idx % 500 == 0:
                print(f"  Epoch {epoch+1} | Batch {batch_idx:4d}/{len(dataloader)} "
                      f"| Loss: {loss.item():.4f}")

        print(f"Epoch {epoch+1}/{n_epochs} | Avg Loss: {total_loss/n_batches:.4f}\n")

    return model
