import math
import time
from metrics import accuracy, f1
from utils import kfold_split


def nb_train_univariate(X, y):
    classes = [-1, 1]
    n_features = len(X[0])

    counts = {c: [0] * n_features for c in classes}
    totals = {c: 0 for c in classes}

    for xi, yi in zip(X, y):
        totals[yi] += 1
        for j in range(n_features):
            if xi[j] > 0.5:
                counts[yi][j] += 1

    probs = {c: [0] * n_features for c in classes}

    for c in classes:
        for j in range(n_features):
            probs[c][j] = (counts[c][j] + 1) / (totals[c] + 2)

    priors = {c: totals[c] / len(y) for c in classes}

    return probs, priors


def nb_predict_univariate(X, probs, priors):
    preds = []
    classes = [-1, 1]

    for xi in X:
        log_likelihood = {}

        for c in classes:
            log_likelihood[c] = math.log(priors[c] + 1e-12)

            for j in range(len(xi)):
                p = probs[c][j]

                if xi[j] > 0.5:
                    log_likelihood[c] += math.log(p + 1e-12)
                else:
                    log_likelihood[c] += math.log(1 - p + 1e-12)

        preds.append(max(classes, key=lambda c: log_likelihood[c]))

    return preds

def mean(values):
    return sum(values) / len(values)


def variance(values, mu):
    return sum((x - mu) ** 2 for x in values) / len(values)


def gaussian_pdf(x, mu, var):
    if var == 0:
        return 1e-12
    return (1.0 / math.sqrt(2 * math.pi * var)) * math.exp(-((x - mu) ** 2) / (2 * var))


def nb_train_gaussian(X, y):
    classes = [-1, 1]
    n_features = len(X[0])

    stats = {
        c: {"mean": [0] * n_features, "var": [0] * n_features, "prior": 0}
        for c in classes
    }

    for c in classes:
        Xc = [X[i] for i in range(len(X)) if y[i] == c]
        stats[c]["prior"] = len(Xc) / len(X)

        for j in range(n_features):
            col = [row[j] for row in Xc]
            mu = mean(col)
            var = variance(col, mu)

            stats[c]["mean"][j] = mu
            stats[c]["var"][j] = var

    return stats


def nb_predict_gaussian(X, stats):
    preds = []
    classes = [-1, 1]

    for xi in X:
        log_likelihood = {}

        for c in classes:
            log_likelihood[c] = math.log(stats[c]["prior"] + 1e-12)

            for j in range(len(xi)):
                mu = stats[c]["mean"][j]
                var = stats[c]["var"][j]
                p = gaussian_pdf(xi[j], mu, var)

                log_likelihood[c] += math.log(p + 1e-12)

        preds.append(max(classes, key=lambda c: log_likelihood[c]))

    return preds

def run_naive_bayes(X, y):
    accuracies_u = []
    f1_u = []
    accuracies_g = []
    f1_g = []

    fold = 1

    for X_train, y_train, X_test, y_test in kfold_split(X, y, k=5):
        print(f"\nFold {fold} (Naive Bayes)")
        fold += 1

        probs_u, priors_u = nb_train_univariate(X_train, y_train)
        preds_u = nb_predict_univariate(X_test, probs_u, priors_u)

        stats_g = nb_train_gaussian(X_train, y_train)
        preds_g = nb_predict_gaussian(X_test, stats_g)

        acc_u = accuracy(y_test, preds_u)
        f1_u.append(f1(y_test, preds_u))
        accuracies_u.append(acc_u)

        acc_g = accuracy(y_test, preds_g)
        f1_g.append(f1(y_test, preds_g))
        accuracies_g.append(acc_g)

        print(f"  Univariado -> Accuracy: {acc_u:.4f} | F1: {f1_u[-1]:.4f}")
        print(f"  Gaussiano  -> Accuracy: {acc_g:.4f} | F1: {f1_g[-1]:.4f}")

    print("\n===== RESULTADOS FINAIS: NAIVE BAYES =====")
    print(
        f"UNIVARIADO: Acurácia média = {sum(accuracies_u)/len(accuracies_u):.4f}, F1 = {sum(f1_u)/len(f1_u):.4f}"
    )
    print(
        f"GAUSSIANO:  Acurácia média = {sum(accuracies_g)/len(accuracies_g):.4f}, F1 = {sum(f1_g)/len(f1_g):.4f}"
    )
