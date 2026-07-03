import numpy as np

class Activation:
    "Collection of activation functions"

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def sigmoid_prime(x):
        s = Activation.sigmoid(x)
        return s * (1 - s)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_prime(x):
        return np.where(x > 0, 1, 0)

    @staticmethod
    def tanh(x):
        return np.tanh(x)

    @staticmethod
    def tanh_prime(x):
        return 1 - Activation.tanh(x) ** 2
    
class NeuralNetwork:
    def __init__(self, input_size=2, model = 'sigmoid',hidden_size=4, output_size=1, seed=42):
        np.random.seed(seed)

        # activation function in hidden layer
        if model == 'sigmoid':
            self.activation = Activation.sigmoid
            self.activation_prime = Activation.sigmoid_prime
        elif model == 'relu':
            self.activation = Activation.relu
            self.activation_prime = Activation.relu_prime
        elif model == 'tanh':
            self.activation = Activation.tanh
            self.activation_prime = Activation.tanh_prime

        # Xavier initialization
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 /input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 /hidden_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        z1 = X@self.W1 + self.b1
        a1 = self.activation(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = Activation.sigmoid(z2)

        cache = {'X' : X, 'z1' : z1, 'a1' : a1, 'z2' : z2, 'a2' : a2}
        return a2, cache
    
    def backward(self, y_true, cache):
        "Backward propagation"
        X = cache['X']
        a1 = cache['a1']
        a2 = cache['a2']

        batch_size = X.shape[0]

        # output layer
        dz2 = (a2 - y_true) / batch_size
        dw2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # hidden layer
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.activation_prime(cache['z1'])
        dw1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return {'dW1' : dw1, 'db1' : db1, 'dW2' : dw2, 'db2' : db2}
    
    def step(self, grads, lr=0.1):
        "SGD: W = W - lr * dW"
        self.W1 -= lr * grads['dW1']
        self.b1 -= lr * grads['db1']
        self.W2 -= lr * grads['dW2']
        self.b2 -= lr * grads['db2']

    def predict(self, X, threshold=0.5):
        "Returns binary predictions"
        y_pred, _ = self.forward(X)
        return (y_pred > threshold).astype(float)
    
    def predict_proba(self, X):
        "Returns probability predictions"
        y_pred, _ = self.forward(X)
        return y_pred