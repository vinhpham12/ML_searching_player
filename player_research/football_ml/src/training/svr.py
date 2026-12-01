import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from ..data_processing.training_data import STAT_FEATURES


PREDICTED_POSITION = "predicted_position"


def train_svr(stats, predicted_positions, ratings):
    preprocess = ColumnTransformer([
        ("stats", StandardScaler(), STAT_FEATURES),
        ("position", OneHotEncoder(handle_unknown="ignore"), [PREDICTED_POSITION]),
    ])
    regressor = Pipeline([
        ("preprocess", preprocess),
        ("svr", SVR(kernel="rbf", C=10, epsilon=0.1)),
    ])
    inputs = stats.assign(**{PREDICTED_POSITION: predicted_positions})
    return regressor.fit(inputs, ratings)


def predict_ratings(regressor, stats, predicted_positions):
    inputs = stats.assign(**{PREDICTED_POSITION: predicted_positions})
    return np.clip(regressor.predict(inputs), 55, 99)
