from dataset import load_arff
from utils import minmax_normalize, encode_labels
from knn import run_knn, dist_euclid, dist_manhattan
from perceptron import run_perceptron
from mlp import run_mlp
from naivebayes import run_naive_bayes
import random

X, y = load_arff("bioresponse.arff")

X = minmax_normalize(X)

combined = list(zip(X, y))
random.shuffle(combined)
X, y = zip(*combined)
X, y = list(X), list(y)

X = X[:1000]
y = y[:1000]

y, mapping = encode_labels(y)

print("Número de instâncias usadas:", len(X))

print("\n============================")
print("  k-NN (Distância Euclidiana)")
print("============================")
run_knn(X, y, dist_euclid, "k-NN (Euclidiana)")

print("\n============================")
print("  k-NN (Distância Manhattan)")
print("============================")
run_knn(X, y, dist_manhattan, "k-NN (Manhattan)")


print("\n============================")
print("         PERCEPTRON")
print("============================")
run_perceptron(X, y)


print("\n============================")
print("            MLP")
print("============================")
run_mlp(X, y)


print("\n============================")
print("        NAIVE BAYES")
print("============================")
run_naive_bayes(X, y)
