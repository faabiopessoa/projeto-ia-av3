import math
import time
from metrics import accuracy, f1
from utils import kfold_split


def dist_euclid(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def dist_manhattan(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def knn_predict(X_train, y_train, x, k, dist_fn):
    distances = []
    for i in range(len(X_train)):
        d = dist_fn(x, X_train[i])
        distances.append((d, y_train[i]))
    distances.sort(key=lambda x: x[0])
    k_labels = [label for _, label in distances[:k]]
    return max(set(k_labels), key=k_labels.count)


def run_knn(X, y, dist_fn, dist_name, k=5):
    accuracies = []
    f1_scores = []
    train_times = []
    test_times = []
    fold_id = 1

    for X_train, y_train, X_test, y_test in kfold_split(X, y, k=7):
        print(f"\nFold {fold_id} ({dist_name})")
        fold_id += 1

        start_train = time.time()
        end_train = time.time()
        train_times.append(end_train - start_train)

        start_test = time.time()
        preds = [knn_predict(X_train, y_train, x, k, dist_fn) for x in X_test]
        end_test = time.time()
        test_times.append(end_test - start_test)

        acc = accuracy(y_test, preds)
        f1s = f1(y_test, preds)
        accuracies.append(acc)
        f1_scores.append(f1s)

        print(f"Accuracy: {acc:.4f} | F1: {f1s:.4f}")

    print(f"\n===== RESULTADOS FINAIS: {dist_name} =====")
    print(f"Acurácia média: {sum(accuracies)/len(accuracies):.4f}")
    print(f"F1 médio:       {sum(f1_scores)/len(f1_scores):.4f}")
    print(f"Tempo treino:   {sum(train_times)/len(train_times):.4f} s")
    print(f"Tempo teste:    {sum(test_times)/len(test_times):.4f} s")
