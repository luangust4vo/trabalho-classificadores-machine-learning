import pandas as pd
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CLASSIFICADORES = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Perceptron": Perceptron(max_iter=1000),
    "Naive Bayes": GaussianNB(),
    "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=2000),
    "SVM (SVC)": SVC(kernel="rbf"),
    "Decision Tree": DecisionTreeClassifier(),
}
TARGET = "class"


def evaluate_classifiers(train_df, test_df):
    X_train = train_df.drop(columns=[TARGET]).values
    y_train = train_df[TARGET].values
    X_test = test_df.drop(columns=[TARGET]).values
    y_test = test_df[TARGET].values

    results = {}

    for name, clf in CLASSIFICADORES.items():
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = np.sum(y_pred == y_test) / len(y_test)
        results[name] = acc

    return results
