import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import PredictionErrorDisplay, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
TRAIN_DATA_PATH = DATA_DIR / "players_master_dataset.csv"
EXTERNAL_DATA_PATH = DATA_DIR / "world_cup_2022" / "players_master_dataset_2022.csv"
PREDICTIONS_PATH = BASE_DIR / "report" / "world_cup_2022_predictions.csv"
TARGET = "overall_rating"


def load_development_data():
    players = pd.read_csv(TRAIN_DATA_PATH)
    matched = players.loc[players["is_matched"].eq(1)]
    ambiguous = matched.duplicated(["national_team", "fbref_name"], keep=False)
    return matched.loc[~ambiguous]


def report_metrics(label, actual, predicted):
    print(f"\n{label} ({len(actual)} cầu thủ)")
    print(f"  R²:   {r2_score(actual, predicted):.4f}")
    print(f"  MAE:  {mean_absolute_error(actual, predicted):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Random Forest và đánh giá trên hai kỳ World Cup")
    parser.add_argument("--no-plot", action="store_true", help="Chạy không cần cửa sổ biểu đồ")
    args = parser.parse_args()

    development = load_development_data()
    numeric_columns = development.select_dtypes(include="number").columns
    excluded_columns = {TARGET, "player_id", "is_matched", "height_cm"}
    feature_columns = [column for column in numeric_columns if column not in excluded_columns]
    X = development[feature_columns]
    y = development[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("forest", RandomForestRegressor(random_state=42)),
    ])
    param_grid = {
        "forest__n_estimators": [100, 150, 200],
        "forest__criterion": ["squared_error", "absolute_error"],
        "forest__max_depth": [10, 15, None],
    }
    search = GridSearchCV(model, param_grid, cv=5, scoring="r2", n_jobs=-1, verbose=1)
    print(f"Huấn luyện trên {len(X_train)} cầu thủ World Cup 2026 với {len(feature_columns)} đặc trưng")
    search.fit(X_train, y_train)
    print(f"Tham số tốt nhất: {search.best_params_}")
    print(f"R² trung bình qua 5 fold: {search.best_score_:.4f}")

    test_predictions = search.predict(X_test)
    report_metrics("Kiểm thử nội bộ World Cup 2026", y_test, test_predictions)

    external = pd.read_csv(EXTERNAL_DATA_PATH)
    external_predictions = search.predict(external[feature_columns])
    report_metrics("Kiểm thử ngoài World Cup 2022", external[TARGET], external_predictions)

    predictions = external[["player_name", "national_team", "position_group", TARGET]].copy()
    predictions["predicted_rating"] = external_predictions
    predictions["absolute_error"] = (predictions[TARGET] - predictions["predicted_rating"]).abs()
    predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")
    print(f"Đã lưu dự đoán World Cup 2022 vào {PREDICTIONS_PATH}")

    if not args.no_plot:
        figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        PredictionErrorDisplay.from_predictions(y_test, test_predictions, ax=axes[0], kind="actual_vs_predicted")
        PredictionErrorDisplay.from_predictions(external[TARGET], external_predictions, ax=axes[1], kind="actual_vs_predicted")
        axes[0].set_title("Kiểm thử nội bộ 2026")
        axes[1].set_title("Kiểm thử ngoài 2022")
        figure.suptitle("Điểm theo công thức và điểm dự đoán")
        plt.show()


if __name__ == "__main__":
    main()
