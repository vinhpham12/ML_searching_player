import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PredictionErrorDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from ..data_processing.dataset_paths import BASE_DIR, MASTER_2022_PATH
from ..data_processing.training_data import (
    POSITIONS,
    POSITION_TARGET,
    RATING_TARGET,
    STAT_FEATURES,
    load_development_data,
)
from .random_forest import train_random_forest
from .svr import PREDICTED_POSITION, predict_ratings, train_svr


PREDICTIONS_PATH = BASE_DIR / "report" / "world_cup_2022_predictions.csv"


def fit_models(training_players):
    stats = training_players[STAT_FEATURES]
    classifier, train_positions = train_random_forest(stats, training_players[POSITION_TARGET])
    regressor = train_svr(stats, train_positions, training_players[RATING_TARGET])
    return classifier, regressor


def predict_players(classifier, regressor, players):
    stats = players[STAT_FEATURES]
    positions = classifier.predict(stats)
    return positions, predict_ratings(regressor, stats, positions)


def report_metrics(label, players, positions, ratings):
    actual_positions = players[POSITION_TARGET]
    actual_ratings = players[RATING_TARGET]
    print(f"\n{label} ({len(players)} cầu thủ)")
    print(f"Random Forest — Accuracy: {accuracy_score(actual_positions, positions):.4f}")
    print(f"Random Forest — Macro F1: {f1_score(actual_positions, positions, labels=POSITIONS, average='macro', zero_division=0):.4f}")
    print(classification_report(actual_positions, positions, labels=POSITIONS, zero_division=0))
    print(f"SVR — MAE:  {mean_absolute_error(actual_ratings, ratings):.4f}")
    print(f"SVR — RMSE: {np.sqrt(mean_squared_error(actual_ratings, ratings)):.4f}")
    print(f"SVR — R²:   {r2_score(actual_ratings, ratings):.4f}")


def plot_results(test_sets):
    _, axes = plt.subplots(2, len(test_sets), figsize=(12, 9), layout="constrained")
    for (label, players, positions, ratings), (matrix_ax, rating_ax) in zip(test_sets, axes.T):
        ConfusionMatrixDisplay.from_predictions(
            players[POSITION_TARGET], positions, labels=POSITIONS, ax=matrix_ax, colorbar=False,
        )
        matrix_ax.set_title(f"Vị trí — {label}")
        matrix_ax.set(xlabel="Vị trí dự đoán", ylabel="Vị trí tham chiếu")
        PredictionErrorDisplay.from_predictions(
            players[RATING_TARGET], ratings, ax=rating_ax, kind="actual_vs_predicted",
        )
        rating_ax.set_title(f"Chấm điểm — {label}")
        rating_ax.set(xlabel="Điểm theo công thức", ylabel="Điểm dự đoán")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Phân loại vị trí bằng Random Forest và chấm điểm bằng SVR")
    parser.add_argument("--no-plot", action="store_true", help="Chạy không cần cửa sổ biểu đồ")
    args = parser.parse_args()

    development = load_development_data()
    train, internal = train_test_split(
        development, test_size=0.2, random_state=42, stratify=development[POSITION_TARGET],
    )
    print(f"Huấn luyện trên {len(train)} cầu thủ World Cup 2026 với {len(STAT_FEATURES)} đặc trưng")
    classifier, regressor = fit_models(train)

    external = pd.read_csv(MASTER_2022_PATH)
    test_sets = []
    for label, players in (("Kiểm thử nội bộ 2026", internal), ("Kiểm thử ngoài 2022", external)):
        positions, ratings = predict_players(classifier, regressor, players)
        report_metrics(label, players, positions, ratings)
        test_sets.append((label, players, positions, ratings))

    _, _, positions, ratings = test_sets[-1]
    predictions = external[["player_name", "national_team", POSITION_TARGET, RATING_TARGET]].copy()
    predictions.insert(3, PREDICTED_POSITION, positions)
    predictions["predicted_rating"] = ratings
    predictions["absolute_error"] = (predictions[RATING_TARGET] - predictions["predicted_rating"]).abs()
    predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")
    print(f"Đã lưu dự đoán World Cup 2022 vào {PREDICTIONS_PATH}")

    if not args.no_plot:
        plot_results(test_sets)


if __name__ == "__main__":
    main()
