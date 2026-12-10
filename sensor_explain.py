"""
Multi-sensor telemetry classification + permutation feature importance
for explainable sensor AI.
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def main():
    X, y = make_classification(
        n_samples=1500,
        n_features=25,
        n_informative=8,
        n_redundant=5,
        n_classes=3,
        random_state=42,
    )
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    print(f"5-Fold CV Accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

    clf.fit(X, y)
    perm = permutation_importance(clf, X, y, n_repeats=5, random_state=42)
    top_sensors = np.argsort(perm.importances_mean)[::-1][:5]
    print("Top 5 informative sensor channels:", top_sensors.tolist())


if __name__ == "__main__":
    main()
