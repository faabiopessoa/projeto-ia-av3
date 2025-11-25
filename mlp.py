import random
import math
import time
from metrics import accuracy, f1
from utils import kfold_split


def sigmoid(x):
    if x < -500:
        x = -500
    if x > 500:
        x = 500
    return 1 / (1 + math.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


def mlp_train(X, y, hidden_size=30, epochs=30, lr=0.005):
    n_features = len(X[0])

    y_bin = [1 if t == 1 else 0 for t in y]

    W1 = [
        [random.uniform(-0.01, 0.01) for _ in range(n_features)]
        for _ in range(hidden_size)
    ]
    b1 = [0.0] * hidden_size

    W2 = [random.uniform(-0.01, 0.01) for _ in range(hidden_size)]
    b2 = 0.0

    for _ in range(epochs):
        for xi, yi in zip(X, y_bin):

            hidden_raw = [
                sum(w * x for w, x in zip(W1[j], xi)) + b1[j]
                for j in range(hidden_size)
            ]
            hidden_act = [sigmoid(v) for v in hidden_raw]

            output_raw = sum(w * h for w, h in zip(W2, hidden_act)) + b2
            output_act = sigmoid(output_raw)

            error = output_act - yi

            dW2 = [error * h for h in hidden_act]
            db2 = error

            d_hidden = [
                W2[j] * error * sigmoid_derivative(hidden_raw[j])
                for j in range(hidden_size)
            ]

            for j in range(hidden_size):
                for k in range(n_features):
                    W1[j][k] -= lr * d_hidden[j] * xi[k]
                b1[j] -= lr * d_hidden[j]

            for j in range(hidden_size):
                W2[j] -= lr * dW2[j]
            b2 -= lr * db2

    return W1, b1, W2, b2


def mlp_predict(X, W1, b1, W2, b2):
    preds = []
    hidden_size = len(W1)

    for xi in X:
        hidden_raw = [
            sum(w * x for w, x in zip(W1[j], xi)) + b1[j] for j in range(hidden_size)
        ]
        hidden_act = [sigmoid(v) for v in hidden_raw]

        output_raw = sum(w * h for w, h in zip(W2, hidden_act)) + b2
        output_act = sigmoid(output_raw)

        preds.append(1 if output_act >= 0.5 else -1)

    return preds


def run_mlp(X, y):
    accuracies = []
    f1_scores = []
    train_times = []
    test_times = []
    fold_id = 1

    for X_train, y_train, X_test, y_test in kfold_split(X, y, k=5):
        print(f"\nFold {fold_id} (MLP)")
        fold_id += 1

        start_train = time.time()
        W1, b1, W2, b2 = mlp_train(X_train, y_train, hidden_size=10, epochs=10, lr=0.01)
        end_train = time.time()
        train_times.append(end_train - start_train)

        start_test = time.time()
        preds = mlp_predict(X_test, W1, b1, W2, b2)
        end_test = time.time()
        test_times.append(end_test - start_test)

        acc = accuracy(y_test, preds)
        f1s = f1(y_test, preds)

        accuracies.append(acc)
        f1_scores.append(f1s)

        print(f"Accuracy: {acc:.4f} | F1: {f1s:.4f}")

    print("\n===== RESULTADOS FINAIS: MLP =====")
    print(f"Acurácia média: {sum(accuracies)/len(accuracies):.4f}")
    print(f"F1 médio:       {sum(f1_scores)/len(f1_scores):.4f}")
    print(f"Tempo treino:   {sum(train_times)/len(train_times):.4f} s")
    print(f"Tempo teste:    {sum(test_times)/len(test_times):.4f} s")
