import numpy as np
from src.data import generate_xor_data
from src.model import NeuralNetwork
from src.train import train
from src.metrics import accuracy_score, precision_score, recall_score, f1_score
import os


if __name__ == '__main__':
    
    X, y = generate_xor_data(random_state=1)
    X_test, y_test = generate_xor_data(random_state=2)
    print('=== TRAINING WITH SIGMOID FUNCTION ===')
    model = NeuralNetwork(hidden_size=4, model='sigmoid')
    histore = train(model, X, y, early_stop=True, epochs=20000, lr=0.1, batch_size=1,verbose=False)

    # check
    y_pred = model.predict(X_test)
    print(f'Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%')
    print(f'Precision: {precision_score(y_test, y_pred) * 100:.2f}%')
    print(f'Recall: {recall_score(y_test, y_pred) * 100:.2f}%')
    print(f'F1 Score: {f1_score(y_test, y_pred) * 100:.2f}%')

    # save
    try:
        os.makedirs('models', exist_ok=True)
        np.savez('models/model_sigmoid.npz', W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2)
        print('Model saved to models/model_sigmoid.npz')
    except Exception as e:
        print(f'Failed to save model: {e}')

    print('*'*50)

    print('=== TRAINING WITH RELU FUNCTION ===')
    model = NeuralNetwork(hidden_size=16, model='relu')
    histore = train(model, X, y, early_stop=True, epochs=20000, lr=0.1, batch_size=32,verbose=False)

    # check
    y_pred = model.predict(X_test)
    print(f'Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%')
    print(f'Precision: {precision_score(y_test, y_pred) * 100:.2f}%')
    print(f'Recall: {recall_score(y_test, y_pred) * 100:.2f}%')
    print(f'F1 Score: {f1_score(y_test, y_pred) * 100:.2f}%')

    # save
    try:
        os.makedirs('models', exist_ok=True)
        np.savez('models/model_relu.npz', W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2)
        print('Model saved to models/model_relu.npz')
    except Exception as e:
        print(f'Failed to save model: {e}')

    print('*'*50)

    print('=== TRAINING WITH TANH FUNCTION ===')
    model = NeuralNetwork(hidden_size=4, model='tanh')
    histore = train(model, X, y, early_stop=True, epochs=20000, lr=0.1, batch_size=X.shape[0],verbose=False)

    # check
    y_pred = model.predict(X_test)
    print(f'Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%')
    print(f'Precision: {precision_score(y_test, y_pred) * 100:.2f}%')
    print(f'Recall: {recall_score(y_test, y_pred) * 100:.2f}%')
    print(f'F1 Score: {f1_score(y_test, y_pred) * 100:.2f}%')

    # save
    try:
        os.makedirs('models', exist_ok=True)
        np.savez('models/model_tanh.npz', W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2)
        print('Model saved to models/model_tanh.npz')
    except Exception as e:
        print(f'Failed to save model: {e}')