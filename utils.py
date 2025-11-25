def minmax_normalize(X):
    mins = [min(col) for col in zip(*X)]
    maxs = [max(col) for col in zip(*X)]
    norm = []
    for row in X:
        norm.append(
            [
                (x - mn) / (mx - mn) if mx != mn else 0
                for x, mn, mx in zip(row, mins, maxs)
            ]
        )
    return norm


def kfold_split(X, y, k=5):
    size = len(X)
    fold_size = size // k
    indices = list(range(size))
    for i in range(k):
        test_idx = indices[i * fold_size : (i + 1) * fold_size]
        train_idx = [j for j in indices if j not in test_idx]
        X_train = [X[j] for j in train_idx]
        y_train = [y[j] for j in train_idx]
        X_test = [X[j] for j in test_idx]
        y_test = [y[j] for j in test_idx]
        yield X_train, y_train, X_test, y_test


def encode_labels(y):
    classes = list(set(y))
    pos = classes[0]
    neg = classes[1]
    mapping = {pos: 1, neg: -1}
    return [mapping[label] for label in y], mapping
