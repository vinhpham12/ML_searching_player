from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def train_random_forest(stats, positions):
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_predictions = cross_val_predict(classifier, stats, positions, cv=folds)
    classifier.fit(stats, positions)
    return classifier, train_predictions
