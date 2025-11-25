def accuracy(true, pred):
    return sum(t == p for t, p in zip(true, pred)) / len(true)


def f1(true, pred):
    classes = set(true)
    f1_sum = 0

    for c in classes:
        tp = sum((t == c and p == c) for t, p in zip(true, pred))
        fp = sum((t != c and p == c) for t, p in zip(true, pred))
        fn = sum((t == c and p != c) for t, p in zip(true, pred))

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1_class = (
            (2 * precision * recall) / (precision + recall)
            if precision + recall > 0
            else 0
        )

        f1_sum += f1_class

    return f1_sum / len(classes)
