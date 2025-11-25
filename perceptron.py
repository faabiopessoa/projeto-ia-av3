import time
from metrics import accuracy, f1
from utils import kfold_split


def perceptron_train(X_train, y_train, epochs=40, learning_rate=1.0):
    n_features = len(X_train[0])
    w = [0.0] * n_features
    b = 0.0

    for _ in range(epochs):
        for x, y in zip(X_train, y_train):
            activation = sum(wi * xi for wi, xi in zip(w, x)) + b
            if y * activation <= 0:
                w = [wi + learning_rate * y * xi for wi, xi in zip(w, x)]
                b += learning_rate * y

    return w, b


def perceptron_predict(X, w, b):
    preds = []
    for x in X:
        activation = sum(wi * xi for wi, xi in zip(w, x)) + b
        preds.append(1 if activation >= 0 else -1)
    return preds


def run_perceptron(X, y):
    accuracies = []
    f1_scores = []
    train_times = []
    test_times = []
    fold_id = 1

    for X_train, y_train, X_test, y_test in kfold_split(X, y, k=5):

        print(f"\nFold {fold_id} (Perceptron)")
        fold_id += 1

        start_train = time.time()
        w, b = perceptron_train(X_train, y_train, epochs=10, learning_rate=1.0)
        end_train = time.time()
        train_times.append(end_train - start_train)

        start_test = time.time()
        preds = perceptron_predict(X_test, w, b)
        end_test = time.time()
        test_times.append(end_test - start_test)

        acc = accuracy(y_test, preds)
        f1s = f1(y_test, preds)

        accuracies.append(acc)
        f1_scores.append(f1s)

        print(f"Accuracy: {acc:.4f} | F1: {f1s:.4f}")

    print("\n===== RESULTADOS FINAIS: PERCEPTRON =====")
    print(f"Acurácia média: {sum(accuracies)/len(accuracies):.4f}")
    print(f"F1 médio:       {sum(f1_scores)/len(f1_scores):.4f}")
    print(f"Tempo treino:   {sum(train_times)/len(train_times):.4f} s")
    print(f"Tempo teste:    {sum(test_times)/len(test_times):.4f} s")
