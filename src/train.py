import numpy as np

def binary_cross_entropy(y_true, y_pred):
    "Binary cross-entropy loss with clipping"
    eps = 1e-8
    y_pred = np.clip(y_pred, eps, 1-eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def train(model, X, y, epochs=100, lr=0.1, batch_size=32, verbose=True, early_stop=True, patience=100, min_delta=1e-4):
    """
    :param X: (batch, 2)
    :param y: (batch, 1)
    """
    history = {'loss' : []}
    best_loss = float('inf')
    no_improve = 0
    n = len(X)

    for epoch in range(epochs):
        idx = np.random.permutation(n)
        epoch_loss = 0

        for i in range(0, n, batch_size):
            batch_idx = idx[i:i+batch_size]
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]

            # forward + loss
            y_pred, cache = model.forward(X_batch)
            loss = binary_cross_entropy(y_batch, y_pred)
            epoch_loss += loss * len(X_batch)

            # backward + step
            grads = model.backward(y_batch, cache)
            model.step(grads, lr=lr)

        history['loss'].append(epoch_loss / n)

        # early stopping
        if early_stop:
            avg_loss = epoch_loss / n
            if best_loss - avg_loss > min_delta:
                best_loss = avg_loss
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:
                print(f'Early stopping at epoch {epoch}')
                break

        if verbose and epoch % 100 == 0:
            print(f'Epoch {epoch:4d}, loss: {loss:.6f}')

    return history