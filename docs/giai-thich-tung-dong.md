# Giải thích từng dòng code World Cup Player Research

**Random Forest đoán vị trí cầu thủ. SVR nhận vị trí vừa đoán cùng các thống kê để chấm điểm.** Dữ liệu World Cup 2026 dùng để huấn luyện và kiểm thử nội bộ. Toàn bộ master 2022 dùng để kiểm thử ngoài.

Các bảng dưới đặt số dòng, lệnh Python và lời giải thích cạnh nhau. Số dòng lấy trực tiếp từ file nguồn. Cột code lược phần thụt đầu dòng để dễ đọc trên bảng. Các dòng trống trong Python chỉ tách khối cho dễ đọc.

- **Đặc trưng** là thông tin mô hình đọc, như số cú sút mỗi 90 phút.
- **Nhãn** là kết quả mô hình cần học, như vị trí gốc hoặc điểm tham chiếu.
- **Fit** là học từ tập train. **Predict** là dùng mô hình đã học để đưa ra kết quả cho từng dòng.
- **Master** là bảng đã hợp nhất để mỗi cầu thủ có một dòng gồm thông tin, chỉ số và nhãn.

## Thứ tự các file hoạt động

```mermaid
flowchart TD
    A["CSV đầu vào 2026 và 2022"] --> B["Ghép bảng và tạo đặc trưng"]
    B --> C["Hai bảng master"]
    C --> D["train_pipeline.py"]
    D -->|"25 cột thống kê"| E["Random Forest đoán vị trí"]
    D -->|"25 cột thống kê"| F["SVR dự đoán điểm"]
    E -->|"predicted_position"| F
    E --> G["Đối chiếu với vị trí gốc"]
    F --> H["Đối chiếu với overall_rating"]
```

| Bước | File | Đầu ra hoặc bước tiếp theo |
| ---: | --- | --- |
| 1 | [dataset_paths.py](#5-dataset_paths) | Cho các script biết đọc CSV ở `raw/` và tìm bảng kết quả ở `processed/`. Đây là file cấu hình được import. |
| 2 | [build_master_dataset.py](#6-build_master_dataset) và [build_world_cup_2022_dataset.py](#7-build_world_cup_2022_dataset) | File 2026 ghép danh sách FIFA với thống kê FBref. File 2022 ghép bốn bảng Kaggle theo tên và đội tuyển. |
| 3 | [player_features.py](#8-player_features) | Được cả hai file build gọi để quy nhóm vị trí, tính chỉ số mỗi 90 phút và tạo nhãn điểm `overall_rating`. Hai file build sau đó ghi bảng master. |
| 4 | [train_pipeline.py](#1-train_pipeline) gọi [training_data.py](#4-training_data) | Lọc dữ liệu 2026 và chia thành **809 cầu thủ huấn luyện, 203 cầu thủ kiểm thử**. Cả hai kỳ đều dùng cùng danh sách 25 đặc trưng. `position_group` đi riêng làm nhãn cho Random Forest. |
| 5 | [random_forest.py](#2-random_forest) | Nhận thống kê và nhãn vị trí để học cách phân loại thành `GK`, `DF`, `MF`, `FW`. Kết quả chuyển tiếp là vị trí dự đoán. |
| 6 | [svr.py](#3-svr) | Học cách chấm điểm từ 25 thống kê và vị trí dự đoán. Nhãn điểm là `overall_rating` do công thức của nhóm tạo. |
| 7 | [train_pipeline.py](#1-train_pipeline) | Chạy dự đoán theo thứ tự Random Forest → SVR trên 203 cầu thủ 2026 và 680 cầu thủ 2022. In chỉ số đánh giá và xuất [CSV dự đoán 2022](../player_research/football_ml/report/world_cup_2022_predictions.csv). |

Nếu hai bảng master đã có sẵn, chạy thẳng `train_pipeline.py`. Ba script phụ phục vụ việc kiểm tra nguồn và dữ liệu: [collect_players.py](#11-collect_players) kiểm tra kết nối FBref, [check_matching.py](#9-check_matching) in các gợi ý ghép tên và [print_unmatched_players.py](#10-print_unmatched_players) xuất danh sách chưa ghép.

## Random Forest tạo cây và chọn vị trí

1. **Tạo 200 cây.** `n_estimators=200` đặt số cây. Mỗi cây học trên một mẫu rút ngẫu nhiên có hoàn lại từ tập huấn luyện. Một cầu thủ có thể xuất hiện nhiều lần trong mẫu của một cây.
2. **Chọn cách chia ở từng nút.** Với mặc định `max_features="sqrt"`, mỗi nút thường xét 5 đặc trưng ngẫu nhiên trong 25 cột. Cây thử các ngưỡng hợp lệ và chọn phép chia giảm Gini nhiều nhất trong số ứng viên được xét. Gini đo mức độ lẫn các vị trí trong một nhóm. `max_depth=15` giới hạn độ sâu cây và `min_samples_leaf=2` yêu cầu tối thiểu hai mẫu ở mỗi lá.
3. **Gộp dự đoán.** Khi đoán vị trí của một cầu thủ mới, cả 200 cây đều tham gia. Mỗi cây đưa ra xác suất cho bốn vị trí. Random Forest lấy trung bình xác suất theo từng vị trí rồi chọn vị trí có giá trị cao nhất. [Tài liệu RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

Ví dụ với **Aaron Mooy** ở tập 2022, câu hỏi đầu tiên của cây số 1 là *“Số lần đánh chặn mỗi 90 phút có ≤ 0,215 không?”*. Mooy có **0,75**, nên đi vào nhánh `> 0,215`. Cây số 2 bắt đầu bằng số lần tắc bóng thành công mỗi 90 phút. Sau khi gộp các cây, `DF` có xác suất trung bình cao nhất, khoảng **76,3%**. Pipeline gửi `DF` sang SVR và nhận **75,38 điểm**. Vị trí gốc `MF` và điểm tham chiếu **73,40** được dùng khi đánh giá. [CSV kết quả 2022](../player_research/football_ml/report/world_cup_2022_predictions.csv)

## SVR chấm điểm và liên hệ với SVM

**SVM** là tên một họ phương pháp. **SVC** thuộc họ này và dùng để phân loại, chẳng hạn trả về `DF` hoặc `MF`. SVC học ranh giới giữa các lớp. **SVR** cũng thuộc họ SVM và dùng để hồi quy, chẳng hạn trả về `75,38` điểm. SVR học một hàm dự đoán số và cho phép sai lệch nhỏ trong lúc huấn luyện. [Hướng dẫn SVM của scikit-learn](https://scikit-learn.org/stable/modules/svm.html)

Trong `svr.py`, `StandardScaler` chuẩn hóa 25 cột số và `OneHotEncoder` đổi vị trí dự đoán thành các cột 0/1. `kernel="rbf"` cho phép SVR học quan hệ phi tuyến. Với `epsilon=0.1`, sai lệch trong phạm vi 0,1 điểm không bị phạt khi huấn luyện. Ví dụ, nếu điểm tham chiếu là 75,00 thì dự đoán 75,05 nằm trong phạm vi này. Dự đoán 75,40 lệch 0,40 điểm, trong đó **0,30 điểm** vượt phạm vi và được tính vào hàm mất mát. `C=10` điều chỉnh mức phạt cho phần vượt đó. [Tài liệu SVR](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)

Để chuẩn bị đầu vào cho SVR, code chia 809 dòng train thành **5 fold**. Vị trí của mỗi cầu thủ được đoán bằng Random Forest học trên bốn fold còn lại. Sau khi tạo xong các dự đoán này, code huấn luyện Random Forest cuối trên đủ 809 dòng rồi huấn luyện SVR bằng thống kê và các vị trí đã dự đoán qua 5 fold. Khi kiểm thử, SVR nhận vị trí từ Random Forest cuối.

## Luồng đọc nhanh

1. Mở phần [train_pipeline](#1-train_pipeline) để thấy chương trình chia dữ liệu, gọi hai mô hình và tính kết quả thế nào.
2. Đọc [random_forest](#2-random_forest) và [svr](#3-svr) để theo dõi vị trí dự đoán được truyền sang bước chấm điểm.
3. Xem [training_data](#4-training_data) để kiểm tra 25 cột đầu vào và cách lọc các dòng 2026 trước khi chia tập.
4. Xem [build_master_dataset](#6-build_master_dataset), [build_world_cup_2022_dataset](#7-build_world_cup_2022_dataset) và [player_features](#8-player_features) để biết các cột và nhãn đến từ đâu.

Khi mới tập đọc, hãy đối chiếu ba dòng 34–36 của `train_pipeline.py`. Dòng 34 lấy thống kê, dòng 35 dùng vị trí gốc làm nhãn cho Random Forest, dòng 36 dùng **vị trí dự đoán** làm đầu vào cho SVR cùng với thống kê. `overall_rating` là điểm tham chiếu do công thức của dự án tạo, nên sai số SVR thể hiện độ khớp với công thức đó.

Lệnh tạo master và lệnh train nằm trong [README](../README.md). [pyproject.toml](../pyproject.toml) khai báo các thư viện và [uv.lock](../uv.lock) ghi phiên bản dùng để dựng lại môi trường.

## 1 train_pipeline

Điểm bắt đầu để train, kiểm thử và xuất kết quả. [Mở train_pipeline.py](../player_research/football_ml/src/training/train_pipeline.py).

### Thư viện và đường dẫn

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import argparse` | Nạp thư viện xử lý tùy chọn dòng lệnh, dùng cho cờ `--no-plot`. |
| 3 | `import matplotlib.pyplot as plt` | Nạp pyplot để tạo và hiển thị biểu đồ. |
| 4 | `import numpy as np` | Nạp NumPy để lấy căn bậc hai khi tính RMSE. |
| 5 | `import pandas as pd` | Nạp Pandas để đọc và xuất CSV. |
| 6 | `from sklearn.metrics import (` | Mở danh sách các công cụ đánh giá nhập từ scikit-learn. |
| 7 | `ConfusionMatrixDisplay,` | Nhập công cụ vẽ ma trận nhầm lẫn của vị trí. |
| 8 | `PredictionErrorDisplay,` | Nhập công cụ vẽ điểm tham chiếu so với điểm dự đoán. |
| 9 | `accuracy_score,` | Nhập hàm tính tỷ lệ dự đoán đúng vị trí. |
| 10 | `classification_report,` | Nhập hàm lập báo cáo precision, recall, F1 và số mẫu của từng vị trí. |
| 11 | `f1_score,` | Nhập hàm tính F1 để lấy trung bình đều giữa bốn vị trí. |
| 12 | `mean_absolute_error,` | Nhập hàm tính MAE, sai lệch tuyệt đối trung bình theo đơn vị điểm. |
| 13 | `mean_squared_error,` | Nhập hàm tính MSE, trung bình của bình phương sai lệch. |
| 14 | `r2_score,` | Nhập hàm tính R², đối chiếu sai số mô hình với mốc dự đoán bằng trung bình. |
| 15 | `)` | Đóng danh sách các công cụ đánh giá được nhập. |
| 16 | `from sklearn.model_selection import train_test_split` | Nhập hàm chia một bảng thành phần train và phần kiểm thử. |
| 18 | `from ..data_processing.dataset_paths import BASE_DIR, MASTER_2022_PATH` | Lấy thư mục gốc của phần ML và đường dẫn đến master 2022. |
| 19 | `from ..data_processing.training_data import (` | Mở nhóm thiết lập và hàm đọc dữ liệu dùng chung cho mô hình. |
| 20 | `POSITIONS,` | Lấy thứ tự bốn nhóm `GK`, `DF`, `MF`, `FW` để hiển thị báo cáo. |
| 21 | `POSITION_TARGET,` | Lấy tên cột chứa nhãn vị trí gốc. |
| 22 | `RATING_TARGET,` | Lấy tên cột chứa điểm tham chiếu. |
| 23 | `STAT_FEATURES,` | Lấy danh sách 25 cột thống kê được phép đưa vào mô hình. |
| 24 | `load_development_data,` | Nhập hàm đọc và lọc master 2026. |
| 25 | `)` | Đóng nhóm các tên nhập từ `training_data.py`. |
| 26 | `from .random_forest import train_random_forest` | Nhập hàm huấn luyện Random Forest và tạo dự đoán vị trí cho SVR. |
| 27 | `from .svr import PREDICTED_POSITION, predict_ratings, train_svr` | Nhập tên cột vị trí dự đoán và các hàm huấn luyện, dự đoán điểm của SVR. |
| 30 | `PREDICTIONS_PATH = BASE_DIR / "report" / "world_cup_2022_predictions.csv"` | Đặt đường dẫn lưu dự đoán từng cầu thủ năm 2022. |

### Huấn luyện và dự đoán

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 33 | `def fit_models(training_players):` | Khai báo hàm huấn luyện hai mô hình từ phần dữ liệu train. |
| 34 | `stats = training_players[STAT_FEATURES]` | Chọn đúng các cột trong `STAT_FEATURES`. Cột vị trí và cột điểm được để riêng. |
| 35 | `classifier, train_positions = train_random_forest(stats, training_players[POSITION_TARGET])` | Dùng vị trí gốc làm nhãn của Random Forest. Hàm trả về mô hình và dự đoán vị trí cho từng dòng train bằng 5 fold. |
| 36 | `regressor = train_svr(stats, train_positions, training_players[RATING_TARGET])` | Huấn luyện SVR bằng thống kê và vị trí dự đoán vừa nhận. `overall_rating` là điểm đích. |
| 37 | `return classifier, regressor` | Trả hai mô hình đã huấn luyện về cho `main()`. |
| 40 | `def predict_players(classifier, regressor, players):` | Khai báo hàm dự đoán vị trí và điểm cho một bảng cầu thủ. |
| 41 | `stats = players[STAT_FEATURES]` | Chọn đúng 25 cột như lúc train để thứ tự và tên đặc trưng khớp. |
| 42 | `positions = classifier.predict(stats)` | Đưa thống kê vào Random Forest để lấy một vị trí cho mỗi dòng. |
| 43 | `return positions, predict_ratings(regressor, stats, positions)` | Trả vị trí cùng điểm SVR tính từ chính vị trí đó. |

### Tính chỉ số và vẽ biểu đồ

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 46 | `def report_metrics(label, players, positions, ratings):` | Khai báo hàm so kết quả dự đoán với các nhãn tham chiếu của một tập. |
| 47 | `actual_positions = players[POSITION_TARGET]` | Lấy vị trí gốc để kiểm tra dự đoán phân loại. |
| 48 | `actual_ratings = players[RATING_TARGET]` | Lấy điểm theo công thức để kiểm tra dự đoán của SVR. |
| 49 | `print(f"\n{label} ({len(players)} cầu thủ)")` | In tên tập kiểm thử và số cầu thủ trong tập. |
| 50 | `print(f"Random Forest — Accuracy: {accuracy_score(actual_positions, positions):.4f}")` | In Accuracy với bốn chữ số thập phân. |
| 51 | `print(f"Random Forest — Macro F1: {f1_score(actual_positions, positions, labels=POSITIONS, average='macro', zero_division=0):.4f}")` | Tính F1 riêng cho bốn vị trí rồi lấy trung bình đều. Dùng 0 khi phép tính của một lớp không xác định. |
| 52 | `print(classification_report(actual_positions, positions, labels=POSITIONS, zero_division=0))` | In precision, recall, F1 và số mẫu cho từng vị trí. |
| 53 | `print(f"SVR — MAE:  {mean_absolute_error(actual_ratings, ratings):.4f}")` | In MAE. Ví dụ giá trị 1,38 nghĩa là lệch khoảng 1,38 điểm mỗi cầu thủ. |
| 54 | `print(f"SVR — RMSE: {np.sqrt(mean_squared_error(actual_ratings, ratings)):.4f}")` | Lấy căn bậc hai của MSE để đưa RMSE về đơn vị điểm. Sai lệch lớn tác động mạnh hơn so với MAE. |
| 55 | `print(f"SVR — R²:   {r2_score(actual_ratings, ratings):.4f}")` | In R² cho điểm dự đoán. Giá trị 1 tương ứng dự đoán khớp hoàn toàn, còn 0 tương ứng mốc trung bình. |
| 58 | `def plot_results(test_sets):` | Khai báo hàm vẽ kết quả cho các tập kiểm thử. |
| 59 | `_, axes = plt.subplots(2, len(test_sets), figsize=(12, 9), layout="constrained")` | Tạo hai hàng biểu đồ và một cột cho mỗi tập. Hàng trên dành cho vị trí, hàng dưới dành cho điểm. |
| 60 | `for (label, players, positions, ratings), (matrix_ax, rating_ax) in zip(test_sets, axes.T):` | Duyệt từng tập cùng hai ô biểu đồ ở cột tương ứng. `axes.T` đổi thứ tự duyệt từ hàng sang cột. |
| 61 | `ConfusionMatrixDisplay.from_predictions(` | Bắt đầu vẽ ma trận nhầm lẫn từ vị trí gốc và vị trí đoán. |
| 62 | `players[POSITION_TARGET], positions, labels=POSITIONS, ax=matrix_ax, colorbar=False,` | Quy định thứ tự bốn vị trí, chọn ô vẽ và tắt thanh màu phụ. |
| 63 | `)` | Đóng lệnh vẽ ma trận. |
| 64 | `matrix_ax.set_title(f"Vị trí — {label}")` | Gắn tên tập kiểm thử lên biểu đồ vị trí. |
| 65 | `matrix_ax.set(xlabel="Vị trí dự đoán", ylabel="Vị trí tham chiếu")` | Ghi tên trục ngang là dự đoán, trục dọc là tham chiếu. |
| 66 | `PredictionErrorDisplay.from_predictions(` | Bắt đầu vẽ biểu đồ so sánh điểm của SVR. |
| 67 | `players[RATING_TARGET], ratings, ax=rating_ax, kind="actual_vs_predicted",` | Đưa điểm tham chiếu và điểm dự đoán vào ô vẽ thứ hai. |
| 68 | `)` | Đóng lệnh vẽ biểu đồ điểm. |
| 69 | `rating_ax.set_title(f"Chấm điểm — {label}")` | Gắn tên tập kiểm thử lên biểu đồ chấm điểm. |
| 70 | `rating_ax.set(xlabel="Điểm theo công thức", ylabel="Điểm dự đoán")` | Đặt tên hai trục để phân biệt hai nguồn điểm. |
| 71 | `plt.show()` | Mở cửa sổ biểu đồ. |

### Chạy cả quy trình

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 74 | `def main():` | Khai báo điểm vào của lệnh train. |
| 75 | `parser = argparse.ArgumentParser(description="Phân loại vị trí bằng Random Forest và chấm điểm bằng SVR")` | Tạo bộ phân tích tùy chọn và dòng mô tả cho `--help`. |
| 76 | `parser.add_argument("--no-plot", action="store_true", help="Chạy không cần cửa sổ biểu đồ")` | Khai báo cờ `--no-plot`. Có cờ thì giá trị của nó là `True`. |
| 77 | `args = parser.parse_args()` | Đọc các tùy chọn người dùng đã truyền. |
| 79 | `development = load_development_data()` | Đọc master 2026 và lấy các cầu thủ đủ điều kiện. |
| 80 | `train, internal = train_test_split(` | Bắt đầu chia bảng 2026 thành hai phần. |
| 81 | `development, test_size=0.2, random_state=42, stratify=development[POSITION_TARGET],` | Giữ 20% để kiểm thử, dùng seed 42 và giữ gần đúng tỷ lệ các vị trí giữa hai phần. |
| 82 | `)` | Đóng lệnh chia dữ liệu. |
| 83 | `print(f"Huấn luyện trên {len(train)} cầu thủ World Cup 2026 với {len(STAT_FEATURES)} đặc trưng")` | In số cầu thủ train và số cột đầu vào. |
| 84 | `classifier, regressor = fit_models(train)` | Huấn luyện hai mô hình trên phần train 2026. |
| 86 | `external = pd.read_csv(MASTER_2022_PATH)` | Đọc master 2022 sau khi đã huấn luyện xong. |
| 87 | `test_sets = []` | Tạo danh sách để giữ kết quả của từng tập, phục vụ vẽ và xuất CSV. |
| 88 | `for label, players in (("Kiểm thử nội bộ 2026", internal), ("Kiểm thử ngoài 2022", external)):` | Duyệt tập kiểm thử nội bộ 2026 trước, rồi đến tập ngoài 2022. |
| 89 | `positions, ratings = predict_players(classifier, regressor, players)` | Dự đoán vị trí và điểm cho tập hiện tại. |
| 90 | `report_metrics(label, players, positions, ratings)` | In chỉ số đánh giá cho tập vừa dự đoán. |
| 91 | `test_sets.append((label, players, positions, ratings))` | Lưu tên tập, bảng gốc và hai mảng dự đoán vào danh sách. |
| 93 | `_, _, positions, ratings = test_sets[-1]` | Lấy hai mảng dự đoán của phần tử cuối, tức tập 2022. Dấu gạch dưới bỏ qua hai giá trị đầu của bộ kết quả. |
| 94 | `predictions = external[["player_name", "national_team", POSITION_TARGET, RATING_TARGET]].copy()` | Sao chép bốn cột nhận diện và tham chiếu sang bảng kết quả. |
| 95 | `predictions.insert(3, PREDICTED_POSITION, positions)` | Chèn vị trí dự đoán vào cột thứ tư vì chỉ số vị trí bắt đầu từ 0. |
| 96 | `predictions["predicted_rating"] = ratings` | Thêm điểm SVR vào bảng xuất. |
| 97 | `predictions["absolute_error"] = (predictions[RATING_TARGET] - predictions["predicted_rating"]).abs()` | Lấy giá trị tuyệt đối của chênh lệch giữa điểm tham chiếu và điểm SVR cho từng cầu thủ. |
| 98 | `predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")` | Ghi CSV bằng UTF-8 có BOM, bỏ chỉ số dòng của Pandas và định dạng số thực đến sáu chữ số thập phân. |
| 99 | `print(f"Đã lưu dự đoán World Cup 2022 vào {PREDICTIONS_PATH}")` | In đường dẫn đến file kết quả. |
| 101 | `if not args.no_plot:` | Kiểm tra người dùng có yêu cầu bỏ biểu đồ hay không. |
| 102 | `plot_results(test_sets)` | Chuyển hai tập kiểm thử cho hàm vẽ khi không có cờ `--no-plot`. |
| 105 | `if __name__ == "__main__":` | Kiểm tra module đang được chạy làm chương trình chính. |
| 106 | `main()` | Gọi `main()`. Việc import module chỉ nạp hàm và các thiết lập. |

## 2 random_forest

Bước một. Học vị trí từ thống kê và tạo dự đoán vị trí để huấn luyện SVR. [Mở random_forest.py](../player_research/football_ml/src/training/random_forest.py).

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `from sklearn.ensemble import RandomForestClassifier` | Nhập mô hình Random Forest cho bài toán phân loại. |
| 2 | `from sklearn.model_selection import StratifiedKFold, cross_val_predict` | Nhập công cụ chia 5 fold theo tỷ lệ lớp và tạo dự đoán cho phần được giữ ra. |
| 5 | `def train_random_forest(stats, positions):` | Khai báo hàm nhận bảng thống kê và nhãn vị trí gốc. |
| 6 | `classifier = RandomForestClassifier(` | Bắt đầu cấu hình Random Forest. |
| 7 | `n_estimators=200,` | Dùng 200 cây quyết định trong mỗi lần fit. |
| 8 | `max_depth=15,` | Giới hạn độ sâu tối đa của mỗi cây là 15. |
| 9 | `min_samples_leaf=2,` | Yêu cầu mỗi lá có ít nhất 2 mẫu khi cây chia nhánh. |
| 10 | `class_weight="balanced_subsample",` | Cân bằng trọng số các vị trí dựa trên tần suất của chúng trong mẫu bootstrap của từng cây. |
| 11 | `random_state=42,` | Cố định seed để lặp lại kết quả khi dùng cùng dữ liệu và môi trường. |
| 12 | `n_jobs=-1,` | Cho phép xây các cây song song trên các lõi CPU khả dụng. |
| 13 | `)` | Đóng cấu hình Random Forest. |
| 14 | `folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Chia phần train thành 5 fold, xáo trộn với seed 42 và giữ tỷ lệ vị trí. |
| 15 | `train_predictions = cross_val_predict(classifier, stats, positions, cv=folds)` | Huấn luyện 5 bản sao mô hình. Mỗi dòng được đoán bởi bản sao đã học trên bốn fold còn lại, để dùng khi train SVR. |
| 16 | `classifier.fit(stats, positions)` | Fit mô hình cuối trên toàn bộ phần train 2026 để dự đoán cho các tập kiểm thử. |
| 17 | `return classifier, train_predictions` | Trả mô hình cuối và vị trí dự đoán theo fold của các dòng train. |

## 3 svr

Bước hai. Học điểm theo thống kê và vị trí dự đoán. [Mở svr.py](../player_research/football_ml/src/training/svr.py).

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import numpy as np` | Nạp NumPy để giới hạn điểm trong thang đã quy định. |
| 2 | `from sklearn.compose import ColumnTransformer` | Nhập bộ xử lý cho phép biến đổi cột số và cột vị trí theo hai cách riêng. |
| 3 | `from sklearn.pipeline import Pipeline` | Nhập `Pipeline` của scikit-learn để lưu bước biến đổi và mô hình trong cùng đối tượng. |
| 4 | `from sklearn.preprocessing import OneHotEncoder, StandardScaler` | Nhập bộ mã hóa vị trí và bộ chuẩn hóa thống kê. |
| 5 | `from sklearn.svm import SVR` | Nhập Support Vector Regression (SVR) để dự đoán một điểm số. |
| 7 | `from ..data_processing.training_data import STAT_FEATURES` | Lấy danh sách cột thống kê giống danh sách của Random Forest. |
| 10 | `PREDICTED_POSITION = "predicted_position"` | Đặt tên cột chứa vị trí do Random Forest dự đoán. |
| 13 | `def train_svr(stats, predicted_positions, ratings):` | Khai báo hàm nhận thống kê, vị trí dự đoán và điểm tham chiếu. |
| 14 | `preprocess = ColumnTransformer([` | Bắt đầu khai báo cách xử lý hai nhóm cột. |
| 15 | `("stats", StandardScaler(), STAT_FEATURES),` | Chuẩn hóa 25 cột số theo trung bình và độ lệch chuẩn học từ dữ liệu train. |
| 16 | `("position", OneHotEncoder(handle_unknown="ignore"), [PREDICTED_POSITION]),` | Đổi vị trí dự đoán thành các cột 0/1. Hạng mục chưa thấy khi train được mã hóa bằng toàn số 0 cho nhóm cột này. |
| 17 | `])` | Đóng danh sách các phép biến đổi. |
| 18 | `regressor = Pipeline([` | Bắt đầu tạo pipeline chấm điểm. |
| 19 | `("preprocess", preprocess),` | Đặt phép biến đổi đầu vào trước bước SVR. |
| 20 | `("svr", SVR(kernel="rbf", C=10, epsilon=0.1)),` | Dùng kernel RBF để học quan hệ phi tuyến. C đặt mức phạt sai lệch ngoài vùng cho phép, còn epsilon đặt độ rộng mỗi phía của vùng đó ở 0,1 điểm. |
| 21 | `])` | Đóng pipeline SVR. |
| 22 | `inputs = stats.assign(**{PREDICTED_POSITION: predicted_positions})` | Tạo bảng đầu vào bằng cách gắn vị trí dự đoán vào thống kê. `**` truyền cặp tên cột và giá trị vào `assign()`. |
| 23 | `return regressor.fit(inputs, ratings)` | Fit lần lượt bước xử lý và SVR với điểm tham chiếu, rồi trả pipeline đã học. |
| 26 | `def predict_ratings(regressor, stats, predicted_positions):` | Khai báo hàm dự đoán điểm bằng pipeline đã fit. |
| 27 | `inputs = stats.assign(**{PREDICTED_POSITION: predicted_positions})` | Gắn vị trí do Random Forest vừa dự đoán vào các thống kê của cầu thủ cần chấm. |
| 28 | `return np.clip(regressor.predict(inputs), 55, 99)` | Dự đoán điểm rồi đưa các giá trị thấp hơn 55 về 55 và cao hơn 99 về 99. |

## 4 training_data

Chuẩn bị dữ liệu 2026 cho bước chia train và test. [Mở training_data.py](../player_research/football_ml/src/data_processing/training_data.py).

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import pandas as pd` | Nạp Pandas để đọc bảng master. |
| 3 | `from .dataset_paths import MASTER_2026_PATH` | Lấy đường dẫn đến bảng master 2026 đã xử lý. |
| 6 | `POSITION_TARGET = "position_group"` | Đặt tên cột nhãn phân loại, dùng cho chia theo vị trí và đánh giá. |
| 7 | `RATING_TARGET = "overall_rating"` | Đặt tên cột điểm đích dùng để huấn luyện và kiểm tra SVR. |
| 8 | `POSITIONS = ("GK", "DF", "MF", "FW")` | Liệt kê bốn lớp theo thứ tự dùng trong báo cáo. |
| 9 | `STAT_FEATURES = [` | Mở danh sách cố định các đặc trưng đầu vào cho hai mô hình. |
| 10 | `"age", "matches", "starts", "minutes", "90s", "goals", "assists",` | Chọn tuổi, thời lượng thi đấu, bàn thắng và kiến tạo. |
| 11 | `"goals_minus_pk", "penalties", "penalties_attempted", "yellow_cards", "red_cards",` | Bổ sung số bàn không tính phạt đền, thống kê phạt đền và thẻ phạt. |
| 12 | `"shots", "shots_on_target", "tackles_won", "interceptions", "goals_p90", "assists_p90",` | Bổ sung số cú sút, chỉ số phòng ngự, bàn thắng và kiến tạo mỗi 90 phút. |
| 13 | `"g_plus_a", "g_plus_a_p90", "shots_p90", "shots_on_target_p90", "shot_accuracy_pct",` | Bổ sung đóng góp bàn thắng, chỉ số dứt điểm mỗi 90 phút và tỷ lệ sút trúng đích. |
| 14 | `"tackles_won_p90", "interceptions_p90",` | Bổ sung tắc bóng thắng và đánh chặn mỗi 90 phút. |
| 15 | `]` | Đóng danh sách 25 cột. Vị trí gốc, điểm đích và chỉ số thủ môn không nằm trong danh sách. |
| 18 | `def load_development_data():` | Khai báo hàm đọc và lọc dữ liệu 2026 trước khi chia train/test. |
| 19 | `players = pd.read_csv(MASTER_2026_PATH)` | Nạp bảng master 2026 từ `processed/`. |
| 20 | `matched = players.loc[players["is_matched"].eq(1)]` | Giữ các dòng có `is_matched = 1`, tức đã ghép được thống kê FBref. |
| 21 | `ambiguous = matched.duplicated(["national_team", "fbref_name"], keep=False)` | Đánh dấu tất cả dòng cùng dùng một cặp đội tuyển và tên FBref. `keep=False` đánh dấu cả dòng xuất hiện đầu tiên. |
| 22 | `return matched.loc[~ambiguous]` | Trả các dòng không bị đánh dấu trùng. Dấu `~` đảo điều kiện Boolean. |

## 5 dataset_paths

Nguồn dùng chung cho các đường dẫn dữ liệu ở cả hai kỳ. [Mở dataset_paths.py](../player_research/football_ml/src/data_processing/dataset_paths.py).

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `from pathlib import Path` | Nhập `Path` để ghép đường dẫn theo cách phù hợp với hệ điều hành. |
| 4 | `BASE_DIR = Path(__file__).resolve().parents[2]` | Tìm thư mục chứa phần ML từ vị trí file Python hiện tại. `parents[2]` trỏ tới `football_ml/`. |
| 5 | `DATA_DIR = BASE_DIR / "data"` | Đi từ thư mục ML vào `data/`. |
| 6 | `WORLD_CUP_2022 = DATA_DIR / "world_cup_2022"` | Đặt thư mục chứa toàn bộ dữ liệu World Cup 2022. |
| 7 | `WORLD_CUP_2026 = DATA_DIR / "world_cup_2026"` | Đặt thư mục chứa toàn bộ dữ liệu World Cup 2026. |
| 9 | `RAW_2022_DIR = WORLD_CUP_2022 / "raw"` | Đặt vị trí các CSV đầu vào 2022. |
| 10 | `RAW_2026_DIR = WORLD_CUP_2026 / "raw"` | Đặt vị trí các CSV đầu vào 2026. |
| 11 | `MASTER_2022_PATH = WORLD_CUP_2022 / "processed" / "players_master_dataset_2022.csv"` | Đặt tên và đường dẫn cho bảng master 2022 sau xử lý. |
| 12 | `MASTER_2026_PATH = WORLD_CUP_2026 / "processed" / "players_master_dataset.csv"` | Đặt tên và đường dẫn cho bảng master 2026 sau xử lý. |
| 13 | `UNMATCHED_2026_PATH = MASTER_2026_PATH.with_name("players_unmatched.csv")` | Thay tên file master 2026 bằng `players_unmatched.csv`, giữ cùng thư mục. |

## 6 build_master_dataset

Tạo master 2026 từ danh sách FIFA và thống kê FBref. [Mở build_master_dataset.py](../player_research/football_ml/src/data_processing/build_master_dataset.py).

### Thư viện, mã đội và ngoại lệ tên

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import re` | Nạp biểu thức chính quy để làm sạch tên CLB. |
| 2 | `import unicodedata` | Nạp công cụ chuẩn hóa Unicode để so tên có dấu và không dấu. |
| 4 | `import pandas as pd` | Nạp Pandas để đọc, biến đổi và xuất bảng. |
| 5 | `from rapidfuzz import process, fuzz` | Nhập hàm tìm tên gần giống và hàm chấm độ giống chuỗi. |
| 7 | `from .dataset_paths import MASTER_2026_PATH, RAW_2026_DIR, UNMATCHED_2026_PATH` | Lấy vị trí thư mục đầu vào và hai file kết quả 2026. |
| 8 | `from .player_features import add_player_features` | Nhập bước tính đặc trưng và điểm dùng chung với 2022. |
| 11 | `TEAM_MAP = {` | Mở từ điển đổi mã đội trong danh sách FIFA sang mã trong khóa FBref. |
| 12 | `'ALG':'DZ', 'ARG':'AR', 'AUT':'AT', 'AUS':'AU', 'BIH':'BA',` | Đổi mã FIFA `ALG` sang mã FBref `DZ` và 4 cặp trên cùng dòng. |
| 13 | `'BEL':'BE', 'BRA':'BR', 'CAN':'CA', 'CIV':'CI', 'COL':'CO',` | Đổi mã FIFA `BEL` sang mã FBref `BE` và 4 cặp trên cùng dòng. |
| 14 | `'CPV':'CV', 'CUW':'CW', 'CZE':'CZ', 'DEU':'DE', 'ECU':'EC',` | Đổi mã FIFA `CPV` sang mã FBref `CV` và 4 cặp trên cùng dòng. |
| 15 | `'EGY':'EG', 'ENG':'ENG', 'ESP':'ES', 'FRA':'FR', 'GHA':'GH',` | Đổi mã FIFA `EGY` sang mã FBref `EG` và 4 cặp trên cùng dòng. |
| 16 | `'HRV':'HR', 'HAI':'HT', 'IRQ':'IQ', 'IRN':'IR', 'JPN':'JP',` | Đổi mã FIFA `HRV` sang mã FBref `HR` và 4 cặp trên cùng dòng. |
| 17 | `'KOR':'KR', 'MAR':'MA', 'MEX':'MX', 'NLD':'NL', 'NOR':'NO',` | Đổi mã FIFA `KOR` sang mã FBref `KR` và 4 cặp trên cùng dòng. |
| 18 | `'NZL':'NZ', 'PAN':'PA', 'PRT':'PT', 'PRY':'PY', 'QAT':'QA',` | Đổi mã FIFA `NZL` sang mã FBref `NZ` và 4 cặp trên cùng dòng. |
| 19 | `'SAU':'SA', 'SCO':'SCT', 'SWE':'SE', 'SEN':'SN', 'TUN':'TN',` | Đổi mã FIFA `SAU` sang mã FBref `SA` và 4 cặp trên cùng dòng. |
| 20 | `'TUR':'TR', 'USA':'US', 'URY':'UY', 'UZB':'UZ', 'ZAF':'ZA',` | Đổi mã FIFA `TUR` sang mã FBref `TR` và 4 cặp trên cùng dòng. |
| 21 | `'COD':'CD', 'CRO':'HR', 'GER':'DE', 'JOR':'JO', 'NED':'NL',` | Đổi mã FIFA `COD` sang mã FBref `CD` và 4 cặp trên cùng dòng. |
| 22 | `'PAR':'PY', 'POR':'PT', 'KSA':'SA', 'RSA':'ZA', 'SUI':'CH',` | Đổi mã FIFA `PAR` sang mã FBref `PY` và 4 cặp trên cùng dòng. |
| 23 | `'URU':'UY'` | Đổi mã FIFA `URU` sang mã FBref `UY`. |
| 24 | `}` | Đóng từ điển mã đội. |
| 26 | `EXCEPTIONS = {` | Mở bảng ngoại lệ. Khóa gồm tên đã chuẩn hóa và mã đội, giá trị là tên cần tìm trong FBref. |
| 27 | `("vinicius jose paixao de oliveira junior", "BR"): "Vinícius Júnior",` | Tra ngoại lệ cho `vinicius jose paixao de oliveira junior` ở đội `BR` bằng tên FBref **Vinícius Júnior**. |
| 28 | `("gabriel fernando de jesus", "BR"): "Gabriel Jesus",` | Tra ngoại lệ cho `gabriel fernando de jesus` ở đội `BR` bằng tên FBref **Gabriel Jesus**. |
| 29 | `("rodrygo silva de goes", "BR"): "Rodrygo",` | Tra ngoại lệ cho `rodrygo silva de goes` ở đội `BR` bằng tên FBref **Rodrygo**. |
| 30 | `("raphael dias belloli", "BR"): "Raphinha",` | Tra ngoại lệ cho `raphael dias belloli` ở đội `BR` bằng tên FBref **Raphinha**. |
| 31 | `("neymar da silva santos junior", "BR"): "Neymar",` | Tra ngoại lệ cho `neymar da silva santos junior` ở đội `BR` bằng tên FBref **Neymar**. |
| 32 | `("ederson santana de moraes", "BR"): "Ederson",` | Tra ngoại lệ cho `ederson santana de moraes` ở đội `BR` bằng tên FBref **Ederson**. |
| 33 | `("alisson ramses becker", "BR"): "Alisson",` | Tra ngoại lệ cho `alisson ramses becker` ở đội `BR` bằng tên FBref **Alisson**. |
| 34 | `("marquinhos marcos aoas correa", "BR"): "Marquinhos",` | Tra ngoại lệ cho `marquinhos marcos aoas correa` ở đội `BR` bằng tên FBref **Marquinhos**. |
| 35 | `("federico santiago valverde dipetta", "UY"): "Federico Valverde",` | Tra ngoại lệ cho `federico santiago valverde dipetta` ở đội `UY` bằng tên FBref **Federico Valverde**. |
| 36 | `("darwin gabriel nunez ribeiro", "UY"): "Darwin Núñez",` | Tra ngoại lệ cho `darwin gabriel nunez ribeiro` ở đội `UY` bằng tên FBref **Darwin Núñez**. |
| 37 | `("lautaro javier martinez", "AR"): "Lautaro Martínez",` | Tra ngoại lệ cho `lautaro javier martinez` ở đội `AR` bằng tên FBref **Lautaro Martínez**. |
| 38 | `("julian alvarez", "AR"): "Julián Álvarez",` | Tra ngoại lệ cho `julian alvarez` ở đội `AR` bằng tên FBref **Julián Álvarez**. |
| 39 | `("enzo jeremias fernandez", "AR"): "Enzo Fernández",` | Tra ngoại lệ cho `enzo jeremias fernandez` ở đội `AR` bằng tên FBref **Enzo Fernández**. |
| 40 | `("alexis mac allister", "AR"): "Alexis Mac Allister"` | Tra ngoại lệ cho `alexis mac allister` ở đội `AR` bằng tên FBref **Alexis Mac Allister**. |
| 41 | `}` | Đóng bảng ngoại lệ. |

### Chuẩn hóa tên, mã đội và câu lạc bộ

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 44 | `def norm(s):` | Khai báo hàm chuẩn hóa một giá trị dùng làm tên cầu thủ. |
| 45 | `if pd.isna(s):` | Kiểm tra giá trị đầu vào có bị thiếu không. |
| 46 | `return ""` | Trả chuỗi rỗng khi tên bị thiếu. |
| 47 | `s = str(s)` | Chuyển đầu vào thành chuỗi để thao tác. |
| 48 | `s = unicodedata.normalize("NFD", s)` | Tách chữ Unicode và dấu theo dạng NFD. |
| 49 | `s = "".join(c for c in s if unicodedata.category(c) != "Mn")` | Ghép lại các ký tự, bỏ dấu thuộc nhóm Unicode `Mn`. |
| 50 | `return s.lower().strip()` | Chuyển thành chữ thường và bỏ khoảng trắng đầu cuối. |
| 52 | `def clean_team_code(val):` | Khai báo hàm lấy mã đội từ một giá trị trong bảng FBref. |
| 53 | `if pd.isna(val):` | Kiểm tra mã đội có bị thiếu không. |
| 54 | `return ""` | Dùng chuỗi rỗng cho mã đội bị thiếu. |
| 55 | `parts = str(val).strip().split()` | Bỏ khoảng trắng đầu cuối rồi tách giá trị thành các từ. |
| 56 | `if len(parts) >= 2:` | Xử lý trường hợp giá trị chứa nhiều từ. |
| 57 | `return parts[0].upper()` | Dùng từ đầu làm mã đội và chuyển thành chữ hoa. |
| 58 | `return str(val).strip().upper()` | Chuyển toàn bộ giá trị thành chữ hoa nếu không có nhiều từ. |
| 60 | `def clean_club_name(val):` | Khai báo hàm làm sạch tên câu lạc bộ. |
| 61 | `if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "nan":` | Xem giá trị thiếu, chuỗi trống và chuỗi `nan` là thông tin CLB không có. |
| 62 | `return "Free Agent"` | Trả giá trị thay thế `Free Agent`. |
| 63 | `s = str(val).strip()` | Bỏ khoảng trắng ở hai đầu tên CLB hiện có. |
| 64 | `s = re.sub(r'^\d+\.[a-z]{2,3}\s+', '', s)` | Bỏ tiền tố đầu chuỗi dạng số, dấu chấm, hai đến ba chữ thường và khoảng trắng. |
| 65 | `return s` | Trả tên CLB đã xử lý. |

### Đọc bảng và gom thống kê theo cầu thủ

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 68 | `print("🚀 Đang nạp các file dữ liệu CSV...")` | In thông báo bắt đầu đọc dữ liệu. |
| 69 | `df_raw = pd.read_csv(RAW_2026_DIR / "players_raw.csv")` | Đọc danh sách đăng ký World Cup 2026. Bảng này quyết định cầu thủ nào xuất hiện trong master. |
| 70 | `df_std = pd.read_csv(RAW_2026_DIR / "player_standard_clean.csv")` | Đọc bảng tiêu chuẩn có số trận, số phút, bàn thắng và các chỉ số cơ bản. |
| 71 | `df_shoot = pd.read_csv(RAW_2026_DIR / "player_shooting_clean.csv")` | Đọc bảng dứt điểm. |
| 72 | `df_def = pd.read_csv(RAW_2026_DIR / "player_defense_clean.csv")` | Đọc bảng phòng ngự. |
| 73 | `df_keep = pd.read_csv(RAW_2026_DIR / "player_keeper_clean.csv")` | Đọc bảng chỉ số thủ môn. |
| 75 | `df_std["team_code"] = df_std["national_team"].apply(clean_team_code)` | Chuẩn hóa mã đội của bảng tiêu chuẩn. |
| 76 | `df_shoot["team_code"] = df_shoot["national_team"].apply(clean_team_code)` | Chuẩn hóa mã đội của bảng dứt điểm theo cùng quy tắc. |
| 77 | `df_def["team_code"] = df_def["national_team"].apply(clean_team_code)` | Chuẩn hóa mã đội của bảng phòng ngự. |
| 78 | `df_keep["team_code"] = df_keep["national_team"].apply(clean_team_code)` | Chuẩn hóa mã đội của bảng thủ môn. |
| 80 | `fbref_data = {}` | Tạo từ điển lưu thống kê FBref theo cặp tên và mã đội. |
| 82 | `for _, row in df_std.iterrows():` | Duyệt từng dòng bảng tiêu chuẩn. Dấu gạch dưới bỏ qua chỉ số dòng. |
| 83 | `name_norm = norm(row["player_name"])` | Tạo tên đã chuẩn hóa để dùng trong khóa. |
| 84 | `team = row["team_code"]` | Lấy mã đội vừa chuẩn hóa ở cột `team_code`. |
| 85 | `key = (name_norm, team)` | Ghép tên và đội thành một khóa tra cứu. |
| 86 | `fbref_data[key] = {` | Bắt đầu tạo bản ghi thống kê của khóa cầu thủ này. |
| 87 | `"fbref_name": row["player_name"],` | Lưu tên FBref gốc để đối chiếu sau khi ghép. |
| 88 | `"matches": row.get("matches", 0),` | Đọc số trận đã thi đấu, mặc định 0 nếu cột vắng mặt. |
| 89 | `"starts": row.get("starts", 0),` | Đọc số trận đá chính. |
| 90 | `"minutes": row.get("minutes", 0),` | Đọc tổng phút ra sân. |
| 91 | `"90s": row.get("90s", 0.0),` | Đọc số đơn vị 90 phút đã chơi. |
| 92 | `"goals": row.get("goals", 0),` | Đọc số bàn thắng. |
| 93 | `"assists": row.get("assists", 0),` | Đọc số kiến tạo. |
| 94 | `"goals_assists": row.get("goals_assists", 0),` | Đọc tổng bàn thắng và kiến tạo từ nguồn. |
| 95 | `"goals_minus_pk": row.get("goals_minus_pk", 0),` | Đọc số bàn không tính phạt đền. |
| 96 | `"penalties": row.get("penalties", 0),` | Đọc số bàn từ phạt đền. |
| 97 | `"penalties_attempted": row.get("penalties_attempted", 0),` | Đọc số quả phạt đền đã thực hiện. |
| 98 | `"yellow_cards": row.get("yellow_cards", 0),` | Đọc số thẻ vàng. |
| 99 | `"red_cards": row.get("red_cards", 0),` | Đọc số thẻ đỏ. |
| 100 | `}` | Đóng bản ghi của một cầu thủ trong bảng tiêu chuẩn. |
| 102 | `for _, row in df_shoot.iterrows():` | Duyệt từng cầu thủ trong bảng dứt điểm. |
| 103 | `key = (norm(row["player_name"]), row["team_code"])` | Tạo cùng kiểu khóa tên và đội để tìm bản ghi tổng. |
| 104 | `if key in fbref_data:` | Chỉ bổ sung thống kê khi khóa đã tồn tại trong bảng tiêu chuẩn. |
| 105 | `fbref_data[key]["shots"] = row.get("shots", 0)` | Thêm tổng số cú sút. |
| 106 | `fbref_data[key]["shots_on_target"] = row.get("shots_on_target", 0)` | Thêm tổng số cú sút trúng đích. |
| 108 | `for _, row in df_def.iterrows():` | Duyệt từng cầu thủ trong bảng phòng ngự. |
| 109 | `key = (norm(row["player_name"]), row["team_code"])` | Tạo khóa từ tên đã chuẩn hóa và mã đội. |
| 110 | `if key in fbref_data:` | Chỉ bổ sung thống kê cho khóa đã có. |
| 111 | `fbref_data[key]["tackles_won"] = row.get("tackles_won", 0)` | Thêm số lần tắc bóng thành công. |
| 112 | `fbref_data[key]["interceptions"] = row.get("interceptions", 0)` | Thêm số lần đánh chặn. |
| 114 | `for _, row in df_keep.iterrows():` | Duyệt từng thủ môn trong bảng chuyên biệt. |
| 115 | `key = (norm(row["player_name"]), row["team_code"])` | Tạo khóa từ tên và mã đội của thủ môn. |
| 116 | `if key in fbref_data:` | Kiểm tra bản ghi tương ứng đã có trong thống kê tiêu chuẩn. |
| 117 | `fbref_data[key]["goals_against"] = row.get("goals_against", 0.0)` | Thêm tổng số bàn thua. |
| 118 | `fbref_data[key]["ga90"] = row.get("ga90", 0.0)` | Thêm số bàn thua mỗi 90 phút. |
| 119 | `fbref_data[key]["shots_on_target_against"] = row.get("shots_on_target_against", 0.0)` | Thêm số cú sút trúng đích mà thủ môn đối mặt. |
| 120 | `fbref_data[key]["saves"] = row.get("saves", 0.0)` | Thêm số lần cứu thua. |
| 121 | `fbref_data[key]["save_pct"] = row.get("save_pct", 0.0)` | Thêm tỷ lệ cứu thua theo phần trăm. |
| 122 | `fbref_data[key]["clean_sheets"] = row.get("clean_sheets", 0.0)` | Thêm số trận giữ sạch lưới. |
| 123 | `fbref_data[key]["clean_sheet_pct"] = row.get("clean_sheet_pct", 0.0)` | Thêm tỷ lệ giữ sạch lưới. |

### Tìm bản ghi FBref cho từng cầu thủ

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 126 | `print("\n🔄 Đang chạy Matching & Tiền xử lý dữ liệu khuyết...")` | In thông báo bắt đầu ghép danh sách FIFA với thống kê đã gom. |
| 128 | `matched_records = []` | Tạo danh sách để tích lũy các dòng đầu ra. |
| 129 | `for _, row in df_raw.iterrows():` | Duyệt từng dòng trong danh sách đăng ký FIFA. |
| 130 | `raw_name = str(row["player_name"])` | Giữ tên gốc ở dạng chuỗi để ghi vào master. |
| 131 | `raw_norm = norm(raw_name)` | Chuẩn hóa tên gốc để tra khóa FBref. |
| 132 | `raw_nat = str(row["national_team"]).strip().upper()` | Làm sạch mã đội FIFA và chuyển thành chữ hoa. |
| 133 | `team_code = TEAM_MAP.get(raw_nat, raw_nat)` | Đổi mã FIFA sang dạng dùng trong FBref. Nếu thiếu ánh xạ thì giữ mã hiện có. |
| 135 | `match_key = None` | Khởi tạo trạng thái chưa tìm ra khóa ghép. |
| 137 | `if (raw_norm, team_code) in fbref_data:` | Thử ghép chính xác theo tên chuẩn hóa và mã đội. |
| 138 | `match_key = (raw_norm, team_code)` | Ghi lại khóa tìm được nếu ghép chính xác thành công. |
| 140 | `if not match_key:` | Chỉ thử đổi thứ tự tên khi chưa ghép được. |
| 141 | `parts = raw_norm.split()` | Tách tên thành các từ. |
| 142 | `if len(parts) >= 2:` | Chỉ đổi thứ tự nếu tên có ít nhất hai từ. |
| 143 | `moved_norm = " ".join([parts[-1]] + parts[:-1])` | Đưa từ cuối lên đầu và giữ thứ tự các từ còn lại. |
| 144 | `if (moved_norm, team_code) in fbref_data:` | Kiểm tra khóa của tên đã đổi thứ tự trong cùng đội. |
| 145 | `match_key = (moved_norm, team_code)` | Chọn khóa này nếu nó xuất hiện trong thống kê. |
| 147 | `if not match_key and (raw_norm, team_code) in EXCEPTIONS:` | Nếu vẫn chưa khớp, kiểm tra bảng tên ngoại lệ. |
| 148 | `target_fb_name = EXCEPTIONS[(raw_norm, team_code)]` | Tra tên FBref được ghi cho ngoại lệ này. |
| 149 | `target_norm = norm(target_fb_name)` | Chuẩn hóa tên FBref vừa tra để có thể tìm bằng khóa. |
| 150 | `if (target_norm, team_code) in fbref_data:` | Kiểm tra khóa ngoại lệ có thật trong bảng thống kê. |
| 151 | `match_key = (target_norm, team_code)` | Chấp nhận ngoại lệ có bản ghi thống kê tương ứng. |
| 153 | `if not match_key:` | Chỉ chuyển sang tìm gần đúng nếu ba cách trước chưa ghép được. |
| 154 | `candidates = [k[0] for k in fbref_data.keys() if k[1] == team_code]` | Lấy các tên FBref thuộc cùng mã đội để giới hạn phạm vi tìm. |
| 155 | `if candidates:` | Chỉ tìm gần đúng nếu có ít nhất một ứng viên cùng đội. |
| 156 | `parts = raw_norm.split()` | Tách tên thành các từ để thử thêm cách đảo tên. |
| 157 | `queries = [raw_norm]` | Bắt đầu danh sách truy vấn với tên chuẩn hóa ban đầu. |
| 158 | `if len(parts) >= 2:` | Kiểm tra tên có đủ hai từ để thử cách thứ hai. |
| 159 | `queries.append(" ".join([parts[-1]] + parts[:-1]))` | Thêm phiên bản đưa từ cuối lên đầu làm truy vấn nữa. |
| 161 | `best_cand = None` | Chưa có tên ứng viên tốt nhất ở thời điểm bắt đầu. |
| 162 | `best_score = 0.0` | Đặt điểm tương đồng tốt nhất ban đầu là 0. |
| 163 | `for q in queries:` | Chạy lần lượt từng cách viết tên trong danh sách truy vấn. |
| 164 | `res = process.extractOne(q, candidates, scorer=fuzz.WRatio)` | Tìm ứng viên có điểm WRatio cao nhất cho truy vấn hiện tại. |
| 165 | `if res and res[1] > best_score:` | So điểm ứng viên vừa tìm với điểm tốt nhất đã lưu. |
| 166 | `best_cand = res[0]` | Ghi lại tên ứng viên mới khi điểm cao hơn. |
| 167 | `best_score = res[1]` | Cập nhật điểm tương đồng tốt nhất. |
| 169 | `if best_cand and best_score >= 75.0:` | Chỉ chấp nhận tên tìm gần đúng khi có ứng viên và điểm đạt ít nhất 75 trên 100. |
| 170 | `match_key = (best_cand, team_code)` | Tạo khóa cuối cùng từ tên ứng viên và mã đội. |

### Tạo dòng đầu ra

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 172 | `rec = {` | Mở bản ghi đầu ra cho cầu thủ hiện tại. |
| 173 | `"player_id": row.get("player_id"),` | Sao chép mã cầu thủ từ danh sách FIFA. |
| 174 | `"player_name": raw_name,` | Giữ nguyên tên gốc để hiển thị trong kết quả. |
| 175 | `"national_team": raw_nat,` | Lưu mã đội tuyển FIFA đã chuyển thành chữ hoa. |
| 176 | `"nationality": row.get("nationality", "Unknown"),` | Lưu quốc tịch hoặc dùng `Unknown` khi cột này vắng mặt. |
| 177 | `"club": clean_club_name(row.get("club")),` | Làm sạch giá trị CLB trước khi ghi. |
| 178 | `"position": str(row.get("position", "MF")).upper(),` | Đưa mã vị trí sang chữ hoa. Dùng `MF` nếu cột vị trí vắng mặt. |
| 179 | `"age": pd.to_numeric(row.get("age"), errors='coerce'),` | Ép tuổi thành số, chuyển giá trị không đọc được thành giá trị thiếu. |
| 180 | `"height_cm": pd.to_numeric(row.get("height_cm"), errors='coerce'),` | Ép chiều cao thành số để có thể xử lý giá trị thiếu ở bước sau. |
| 181 | `"is_matched": 1 if match_key else 0` | Đánh dấu 1 nếu đã tìm được khóa ghép, ngược lại đánh dấu 0. |
| 182 | `}` | Đóng bản ghi thông tin định danh. |
| 184 | `if match_key:` | Kiểm tra có khóa ghép thành công hay không. |
| 185 | `stats = fbref_data[match_key]` | Lấy toàn bộ thống kê FBref bằng khóa đã tìm. |
| 186 | `rec.update(stats)` | Gắn thống kê đó vào bản ghi cầu thủ. |
| 187 | `else:` | Xử lý trường hợp không tìm được bản ghi phù hợp. |
| 188 | `rec.update({` | Bắt đầu bổ sung các giá trị thay thế cho thống kê bị thiếu. |
| 189 | `"fbref_name": "Not in FBref", "matches": 0, "starts": 0, "minutes": 0, "90s": 0.0,` | Ghi nhãn thay thế cho tên FBref và đặt thống kê ra sân bằng 0. |
| 190 | `"goals": 0, "assists": 0, "goals_assists": 0, "goals_minus_pk": 0,` | Điền 0 cho bàn thắng, kiến tạo và bàn không tính phạt đền. |
| 191 | `"penalties": 0, "penalties_attempted": 0, "yellow_cards": 0, "red_cards": 0,` | Điền 0 cho thống kê phạt đền và thẻ phạt. |
| 192 | `"shots": 0, "shots_on_target": 0, "tackles_won": 0, "interceptions": 0,` | Điền 0 cho cú sút, tắc bóng và đánh chặn. |
| 193 | `"goals_against": 0.0, "ga90": 0.0, "shots_on_target_against": 0.0,` | Điền 0 cho bàn thua và cú sút trúng đích đối mặt. |
| 194 | `"saves": 0.0, "save_pct": 0.0, "clean_sheets": 0.0, "clean_sheet_pct": 0.0` | Điền 0 cho số lần cứu thua và thống kê giữ sạch lưới. |
| 195 | `})` | Đóng bản cập nhật giá trị thay thế. |
| 197 | `matched_records.append(rec)` | Thêm dòng của cầu thủ hiện tại vào danh sách kết quả. |
| 199 | `df_master = pd.DataFrame(matched_records)` | Chuyển danh sách bản ghi thành bảng Pandas. |

### Điền giá trị thiếu, tính đặc trưng và xuất CSV

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 202 | `print("🧹 Đang thực hiện Tiền xử lý dữ liệu khuyết (Imputation = 0)...")` | In thông báo bước xử lý giá trị thiếu. |
| 204 | `df_master["age"] = df_master["age"].fillna(df_master["age"].median())` | Dùng trung vị tuổi để điền cho các dòng bị thiếu tuổi. |
| 205 | `df_master["height_cm"] = df_master["height_cm"].fillna(df_master["height_cm"].median())` | Dùng trung vị chiều cao để điền cho các dòng bị thiếu chiều cao. |
| 207 | `num_cols = ["matches", "starts", "minutes", "90s", "goals", "assists", "goals_assists",` | Bắt đầu danh sách các cột thống kê cần ép kiểu số. |
| 208 | `"goals_minus_pk", "penalties", "penalties_attempted", "yellow_cards", "red_cards",` | Thêm nhóm bàn không tính phạt đền, phạt đền và thẻ vào danh sách. |
| 209 | `"shots", "shots_on_target", "tackles_won", "interceptions", "goals_against",` | Thêm nhóm dứt điểm, phòng ngự và bàn thua. |
| 210 | `"ga90", "shots_on_target_against", "saves", "save_pct", "clean_sheets", "clean_sheet_pct"]` | Thêm các chỉ số thủ môn còn lại rồi đóng danh sách. |
| 212 | `for col in num_cols:` | Duyệt từng tên cột thống kê trong danh sách. |
| 213 | `df_master[col] = pd.to_numeric(df_master[col], errors='coerce').fillna(0)` | Ép mỗi cột thành số và điền 0 cho giá trị thiếu hoặc không ép kiểu được. |
| 215 | `df_master = add_player_features(df_master)` | Thêm nhóm vị trí, chỉ số mỗi 90 phút và điểm theo công thức. |
| 217 | `MASTER_2026_PATH.parent.mkdir(parents=True, exist_ok=True)` | Tạo thư mục đích cho bảng master nếu cần, kể cả khi chưa có thư mục cha. |
| 218 | `df_master.to_csv(MASTER_2026_PATH, index=False, encoding='utf-8-sig')` | Ghi toàn bộ bảng master ra CSV, bỏ chỉ số dòng Pandas. |
| 220 | `df_unmatched = df_master[df_master["is_matched"] == 0]` | Lấy các cầu thủ chưa ghép để xuất riêng phục vụ kiểm tra dữ liệu. |
| 221 | `df_unmatched.to_csv(UNMATCHED_2026_PATH, index=False, encoding='utf-8-sig')` | Ghi danh sách chưa ghép vào CSV bên cạnh bảng master. |
| 223 | `print(f"\n✅ TIỀN XỬ LÝ HOÀN TẤT & ĐÃ XUẤT THÀNH CÔNG:")` | In thông báo hoàn thành bước xử lý. |
| 224 | `print(f"  📍 Tệp Master Dataset: {MASTER_2026_PATH}")` | In đường dẫn bảng master 2026. |
| 225 | `print(f"  📍 Tệp Cầu thủ chưa khớp (Đã điền 0): {UNMATCHED_2026_PATH}")` | In đường dẫn danh sách chưa ghép. |
| 226 | `print(f"  ✨ Tổng số ô Null còn lại trong Master Dataset: {df_master.isnull().sum().sum()}")` | Đếm ô còn thiếu trong toàn bộ bảng và in kết quả. |

## 7 build_world_cup_2022_dataset

Tạo master 2022 từ bốn file Kaggle và chuẩn hóa để dùng chung với dữ liệu 2026. [Mở build_world_cup_2022_dataset.py](../player_research/football_ml/src/data_processing/build_world_cup_2022_dataset.py).

### Thư viện và bảng đổi tên cột

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import pandas as pd` | Nhập Pandas để đọc, ghép và xuất CSV. |
| 3 | `from .dataset_paths import MASTER_2022_PATH, RAW_2022_DIR` | Lấy đường dẫn đến dữ liệu đầu vào và file master 2022. |
| 4 | `from .player_features import add_player_features` | Nhập cùng hàm tính đặc trưng và điểm mà bộ 2026 dùng. |
| 7 | `PLAYER_KEY = ["player_name", "national_team"]` | Xác định cặp cột tên và đội tuyển dùng làm khóa ghép. |
| 9 | `STANDARD_COLUMNS = {` | Mở bảng ánh xạ tên cột gốc sang tên chuẩn của dự án cho dữ liệu tiêu chuẩn. |
| 10 | `"position": "position",` | Giữ cột vị trí gốc. |
| 11 | `"club": "club",` | Giữ tên cột câu lạc bộ. |
| 12 | `"age": "age",` | Giữ tên cột tuổi để chuyển sang số năm nguyên ở bước sau. |
| 13 | `"games": "matches",` | Đổi tên số trận từ `games` thành `matches`. |
| 14 | `"games_starts": "starts",` | Đổi số trận đá chính thành `starts`. |
| 15 | `"minutes": "minutes",` | Giữ tên cột số phút thi đấu. |
| 16 | `"minutes_90s": "90s",` | Đổi số đơn vị 90 phút thành `90s`. |
| 17 | `"goals": "goals",` | Giữ tên cột bàn thắng. |
| 18 | `"assists": "assists",` | Giữ tên cột kiến tạo. |
| 19 | `"goals_pens": "goals_minus_pk",` | Đổi tên cột bàn thắng không tính phạt đền. |
| 20 | `"pens_made": "penalties",` | Đổi tên cột phạt đền thành bàn cho khớp với 2026. |
| 21 | `"pens_att": "penalties_attempted",` | Đổi tên cột số quả phạt đền đã thực hiện. |
| 22 | `"cards_yellow": "yellow_cards",` | Đổi tên cột thẻ vàng về chuẩn chung. |
| 23 | `"cards_red": "red_cards",` | Đổi tên cột thẻ đỏ về chuẩn chung. |
| 24 | `}` | Đóng bảng ánh xạ cho bảng tiêu chuẩn. |
| 25 | `SHOOTING_COLUMNS = {"shots": "shots", "shots_on_target": "shots_on_target"}` | Chọn hai cột của bảng dứt điểm là cú sút và cú sút trúng đích. |
| 26 | `DEFENSE_COLUMNS = {"tackles_won": "tackles_won", "interceptions": "interceptions"}` | Chọn hai cột của bảng phòng ngự là tắc bóng thành công và đánh chặn. |
| 27 | `KEEPER_COLUMNS = {` | Mở bảng ánh xạ cho chỉ số thủ môn. |
| 28 | `"gk_goals_against": "goals_against",` | Đổi tên cột tổng số bàn thua. |
| 29 | `"gk_goals_against_per90": "ga90",` | Đổi tên cột số bàn thua mỗi 90 phút thành `ga90`. |
| 30 | `"gk_shots_on_target_against": "shots_on_target_against",` | Đổi tên số cú sút trúng đích phải đối mặt. |
| 31 | `"gk_saves": "saves",` | Đổi tên số lần cứu thua. |
| 32 | `"gk_save_pct": "save_pct",` | Đổi tên tỷ lệ cứu thua. |
| 33 | `"gk_clean_sheets": "clean_sheets",` | Đổi tên số trận giữ sạch lưới. |
| 34 | `"gk_clean_sheets_pct": "clean_sheet_pct",` | Đổi tên tỷ lệ giữ sạch lưới. |
| 35 | `}` | Đóng bảng ánh xạ thủ môn. |

### Đọc CSV và kiểm tra khóa

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 38 | `def read_player_table(filename, columns):` | Khai báo hàm đọc một bảng theo tên file và danh sách cột cần thiết. |
| 39 | `column_map = {"player": "player_name", "team": "national_team", **columns}` | Gộp định nghĩa tên cột cầu thủ, đội tuyển và ánh xạ riêng của bảng. |
| 40 | `table = pd.read_csv(RAW_2022_DIR / filename, usecols=list(column_map))` | Chỉ đọc các cột cần dùng từ thư mục dữ liệu đầu vào. |
| 41 | `table = table.rename(columns=column_map)` | Đổi tên các cột vừa đọc theo ánh xạ. |
| 42 | `if table[PLAYER_KEY].isna().any().any() or table.duplicated(PLAYER_KEY).any():` | Phát hiện nếu bất kỳ thành phần nào của khóa bị thiếu hoặc cặp khóa bị trùng. |
| 43 | `raise ValueError(f"{filename}: khóa cầu thủ và đội tuyển bị thiếu hoặc trùng")` | Dừng và báo tên file có lỗi khóa. |
| 44 | `return table` | Trả bảng đã đổi tên và kiểm tra. |
| 47 | `def player_keys(table):` | Khai báo hàm lấy tập khóa mà các bảng dùng để so sánh người chơi. |
| 48 | `return pd.MultiIndex.from_frame(table[PLAYER_KEY])` | Dùng `MultiIndex` để biểu diễn mỗi khóa bằng cặp tên và đội. |

### Ghép, làm sạch rồi xuất bảng master

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 51 | `def build_dataset():` | Khai báo hàm hợp nhất toàn bộ dữ liệu 2022. |
| 52 | `players = read_player_table("player_stats.csv", STANDARD_COLUMNS)` | Đọc bảng thống kê tiêu chuẩn làm bảng gốc. |
| 53 | `shooting = read_player_table("player_shooting.csv", SHOOTING_COLUMNS)` | Đọc bảng dứt điểm. |
| 54 | `defense = read_player_table("player_defense.csv", DEFENSE_COLUMNS)` | Đọc bảng phòng ngự. |
| 55 | `keepers = read_player_table("player_keepers.csv", KEEPER_COLUMNS)` | Đọc bảng thống kê thủ môn. |
| 57 | `expected_players = player_keys(players)` | Lấy các khóa cầu thủ từ bảng gốc để kiểm tra các bảng bổ sung. |
| 58 | `for table, label in ((shooting, "dứt điểm"), (defense, "phòng ngự")):` | Duyệt bảng dứt điểm và bảng phòng ngự cùng tên dùng báo lỗi. |
| 59 | `if not player_keys(table).sort_values().equals(expected_players.sort_values()):` | Sắp xếp khóa hai bên để so thành viên, bất kể thứ tự dòng. |
| 60 | `raise ValueError(f"Danh sách cầu thủ trong bảng {label} lệch bảng chính")` | Dừng khi danh sách cầu thủ của bảng bổ sung lệch bảng gốc. |
| 61 | `players = players.merge(table, on=PLAYER_KEY, validate="one_to_one", how="left")` | Ghép bổ sung theo tên và đội, giữ các dòng của bảng gốc và kiểm tra ghép một đối một. |
| 63 | `goalkeeper_rows = players["position"].eq("GK")` | Đánh dấu các dòng cầu thủ có vị trí `GK`. |
| 64 | `expected_keepers = player_keys(players.loc[goalkeeper_rows])` | Lấy những khóa thủ môn cần có theo bảng gốc. |
| 65 | `if not player_keys(keepers).sort_values().equals(expected_keepers.sort_values()):` | Kiểm tra bảng thủ môn có đúng các khóa đó. |
| 66 | `raise ValueError("Danh sách thủ môn lệch giữa hai bảng")` | Dừng khi danh sách thủ môn giữa hai bảng khác nhau. |
| 68 | `undefined_keeper_rates = ["save_pct", "clean_sheet_pct"]` | Chỉ định hai cột tỷ lệ có thể bị thiếu ở nguồn. |
| 69 | `keepers[undefined_keeper_rates] = keepers[undefined_keeper_rates].fillna(0)` | Điền 0 cho hai tỷ lệ thủ môn nếu thiếu. |
| 70 | `players = players.merge(keepers, on=PLAYER_KEY, validate="one_to_one", how="left")` | Gắn chỉ số thủ môn vào bảng tổng hợp bằng cặp tên và đội. |
| 71 | `keeper_stats = list(KEEPER_COLUMNS.values())` | Lấy các tên cột thủ môn sau khi đã đổi về chuẩn chung. |
| 72 | `players[keeper_stats] = players[keeper_stats].where(players["position"].eq("GK"), 0)` | Giữ chỉ số thủ môn ở các dòng GK, đặt các cột đó bằng 0 cho cầu thủ sân. |
| 74 | `years = players["age"].astype("string").str.split("-", n=1).str[0]` | Tách phần số năm khỏi tuổi dạng `32-094` và giữ `32`. |
| 75 | `players["age"] = pd.to_numeric(years).astype("int64")` | Đổi phần tuổi vừa tách thành số nguyên. |
| 76 | `players["club"] = players["club"].fillna("Unknown")` | Điền `Unknown` cho CLB bị thiếu. |
| 77 | `players["goals_assists"] = players["goals"] + players["assists"]` | Tạo số lần đóng góp vào bàn thắng bằng bàn thắng cộng kiến tạo. |
| 79 | `if not players["position"].isin(["GK", "DF", "MF", "FW"]).all():` | Kiểm tra mọi vị trí nguồn thuộc bốn nhóm được hỗ trợ. |
| 80 | `raise ValueError("Dữ liệu 2022 có vị trí cầu thủ không hợp lệ")` | Báo lỗi nếu có vị trí nằm ngoài các nhóm. |
| 81 | `if players.isna().any().any():` | Kiểm tra xem bảng vừa ghép còn ô thiếu không. |
| 82 | `raise ValueError("Dữ liệu 2022 còn giá trị thiếu sau khi ghép")` | Dừng khi dữ liệu cần xử lý thêm trước khi tính đặc trưng. |
| 84 | `return add_player_features(players)` | Tính thêm đặc trưng và điểm bằng hàm dùng chung rồi trả bảng. |
| 87 | `if __name__ == "__main__":` | Kiểm tra module đang chạy làm chương trình chính. |
| 88 | `dataset = build_dataset()` | Chạy bước hợp nhất để tạo bảng. |
| 89 | `MASTER_2022_PATH.parent.mkdir(parents=True, exist_ok=True)` | Tạo thư mục `processed/` nếu chưa có. |
| 90 | `dataset.to_csv(MASTER_2022_PATH, index=False, encoding="utf-8-sig")` | Ghi master 2022 ra CSV UTF-8 có BOM và bỏ chỉ số dòng Pandas. |
| 91 | `print(f"Đã lưu {len(dataset)} cầu thủ World Cup 2022 vào {MASTER_2022_PATH}")` | In số cầu thủ và đường dẫn đến bảng kết quả. |

## 8 player_features

Tạo chỉ số và nhãn điểm cho hai bảng master. [Mở player_features.py](../player_research/football_ml/src/data_processing/player_features.py).

### Quy nhóm vị trí

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import numpy as np` | Nạp NumPy để tính tỷ lệ, làm tròn và giới hạn điểm. |
| 4 | `def get_position_group(pos):` | Khai báo hàm quy vị trí nguồn về một trong bốn lớp. |
| 5 | `pos = str(pos).upper()` | Chuyển mã vị trí sang chuỗi chữ hoa để so sánh nhất quán. |
| 6 | `if 'GK' in pos:` | Kiểm tra chuỗi có mã thủ môn. |
| 7 | `return 'GK'` | Trả về nhóm thủ môn khi điều kiện trên đúng. |
| 8 | `elif 'DF' in pos or 'CB' in pos or 'LB' in pos or 'RB' in pos:` | Kiểm tra mã hậu vệ tổng quát hoặc hậu vệ trung tâm, trái, phải. |
| 9 | `return 'DF'` | Quy các mã vừa kiểm tra về nhóm hậu vệ. |
| 10 | `elif 'MF' in pos or 'CM' in pos or 'DM' in pos or 'AM' in pos:` | Kiểm tra mã tiền vệ tổng quát, trung tâm, phòng ngự hoặc tấn công. |
| 11 | `return 'MF'` | Quy các mã vừa kiểm tra về nhóm tiền vệ. |
| 12 | `elif 'FW' in pos or 'ST' in pos or 'RW' in pos or 'LW' in pos:` | Kiểm tra mã tiền đạo, trung phong hoặc tiền đạo cánh. |
| 13 | `return 'FW'` | Quy các mã vừa kiểm tra về nhóm tiền đạo. |
| 14 | `return 'MF'` | Dùng nhóm tiền vệ làm giá trị mặc định nếu không nhận ra mã. |

### Tính điểm tham chiếu theo công thức

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 17 | `def calculate_overall_rating(row):` | Khai báo hàm tạo điểm tham chiếu từ một dòng cầu thủ. |
| 18 | `pos = row["position_group"]` | Lấy nhóm vị trí để chọn công thức cộng điểm tương ứng. |
| 19 | `mins = row["minutes"]` | Lấy tổng phút đã thi đấu. |
| 20 | `n90_raw = row["90s"]` | Lấy số đơn vị 90 phút từ dữ liệu. |
| 21 | `n90_eff = max(n90_raw, 1.0)` | Khi tạo điểm, đặt mẫu số tối thiểu là 1 để giảm ảnh hưởng của các lần ra sân ngắn. |
| 23 | `base_score = 65.0` | Đặt điểm nền là 65. |
| 24 | `time_factor = min(1.0, mins / 360.0) * 6.0` | Cộng tối đa 6 điểm cho thời lượng thi đấu. Mức tối đa đạt từ 360 phút. |
| 25 | `score = base_score + time_factor` | Khởi tạo điểm tạm bằng điểm nền cộng phần thời lượng. |
| 27 | `if pos == 'GK':` | Chọn nhánh chấm điểm dành cho thủ môn. |
| 28 | `if mins > 0:` | Chỉ áp dụng các khoản cộng và trừ của thủ môn khi đã thi đấu. |
| 29 | `score += min(12.0, (row["clean_sheets"] * 3.0))` | Cộng 3 điểm mỗi trận giữ sạch lưới, tối đa 12. |
| 30 | `score += min(8.0, (row["save_pct"] * 0.08))` | Nhân tỷ lệ cứu thua với 0,08, cộng tối đa 8 điểm. |
| 31 | `score -= (row["ga90"] * 1.5)` | Trừ số bàn thua mỗi 90 phút nhân 1,5. |
| 32 | `elif pos == 'DF':` | Chọn nhánh chấm điểm dành cho hậu vệ. |
| 33 | `score += min(10.0, (row["tackles_won"] / n90_eff) * 2.5)` | Cộng điểm từ tắc bóng thành công mỗi đơn vị 90 phút đã điều chỉnh, tối đa 10. |
| 34 | `score += min(10.0, (row["interceptions"] / n90_eff) * 2.5)` | Cộng điểm từ đánh chặn mỗi đơn vị 90 phút đã điều chỉnh, tối đa 10. |
| 35 | `score += min(10.0, (row["g_plus_a"] * 2.5))` | Cộng 2,5 điểm cho mỗi bàn thắng hoặc kiến tạo, tối đa 10. |
| 36 | `elif pos == 'MF':` | Chọn nhánh chấm điểm dành cho tiền vệ. |
| 37 | `score += min(12.0, (row["assists"] / n90_eff) * 5.0)` | Nhân kiến tạo trên mẫu số đã điều chỉnh với 5, cộng tối đa 12 điểm. |
| 38 | `score += min(10.0, (row["goals"] / n90_eff) * 4.0)` | Nhân bàn thắng trên mẫu số đã điều chỉnh với 4, cộng tối đa 10 điểm. |
| 39 | `score += min(6.0, (row["tackles_won"] / n90_eff) * 1.5)` | Cộng điểm từ tắc bóng thành công, tối đa 6. |
| 40 | `score += min(6.0, (row["interceptions"] / n90_eff) * 1.5)` | Cộng điểm từ đánh chặn, tối đa 6. |
| 41 | `elif pos == 'FW':` | Chọn nhánh chấm điểm dành cho tiền đạo. |
| 42 | `score += min(16.0, (row["goals"] / n90_eff) * 5.0)` | Cộng điểm từ bàn thắng trên mẫu số đã điều chỉnh, tối đa 16. |
| 43 | `score += min(10.0, (row["assists"] / n90_eff) * 4.0)` | Cộng điểm từ kiến tạo trên mẫu số đã điều chỉnh, tối đa 10. |
| 44 | `score += min(5.0, (row["shot_accuracy_pct"] * 0.05))` | Cộng điểm từ tỷ lệ sút trúng đích, tối đa 5. |
| 46 | `score -= (row["yellow_cards"] * 1.0 + row["red_cards"] * 3.0)` | Trừ 1 điểm mỗi thẻ vàng và 3 điểm mỗi thẻ đỏ ở mọi vị trí. |
| 47 | `return float(np.round(np.clip(score, 55.0, 99.0), 1))` | Giới hạn điểm trong khoảng 55–99, làm tròn một chữ số thập phân rồi trả số thực. |

### Thêm các cột dùng cho mô hình

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 50 | `def add_player_features(players):` | Khai báo hàm bổ sung đặc trưng và nhãn cho toàn bộ bảng. |
| 51 | `players = players.copy()` | Tạo bản sao để các phép gán không sửa bảng được truyền vào. |
| 52 | `players["position_group"] = players["position"].apply(get_position_group)` | Áp dụng quy tắc nhóm vị trí cho từng dòng, tạo nhãn `position_group`. |
| 54 | `n90_actual = np.maximum(players["90s"].values, 0.1)` | Tạo mẫu số tính các cột mỗi 90 phút. Dùng ít nhất 0,1 để tránh chia cho 0. Công thức điểm ở dòng 21 có ngưỡng riêng là 1. |
| 56 | `players["goals_p90"] = np.round(players["goals"] / n90_actual, 2)` | Chia số bàn thắng cho mẫu số và làm tròn hai chữ số thập phân. |
| 57 | `players["assists_p90"] = np.round(players["assists"] / n90_actual, 2)` | Tính số kiến tạo mỗi 90 phút theo cách tương tự. |
| 58 | `players["g_plus_a"] = players["goals"] + players["assists"]` | Tạo tổng số bàn thắng cộng kiến tạo. |
| 59 | `players["g_plus_a_p90"] = np.round(players["g_plus_a"] / n90_actual, 2)` | Tính tổng này mỗi 90 phút. |
| 60 | `players["shots_p90"] = np.round(players["shots"] / n90_actual, 2)` | Tính số cú sút mỗi 90 phút. |
| 61 | `players["shots_on_target_p90"] = np.round(players["shots_on_target"] / n90_actual, 2)` | Tính số cú sút trúng đích mỗi 90 phút. |
| 62 | `players["shot_accuracy_pct"] = np.where(` | Mở phép chọn cách tính tỷ lệ sút trúng đích theo từng dòng. |
| 63 | `players["shots"] > 0,` | Dùng nhánh tính tỷ lệ khi cầu thủ có ít nhất một cú sút. |
| 64 | `np.round((players["shots_on_target"] / players["shots"]) * 100, 1),` | Chia cú sút trúng đích cho tổng cú sút, nhân 100 và làm tròn một chữ số. |
| 65 | `0.0` | Gán 0 cho tỷ lệ khi cầu thủ chưa có cú sút. |
| 66 | `)` | Đóng phép chọn tỷ lệ. |
| 67 | `players["tackles_won_p90"] = np.round(players["tackles_won"] / n90_actual, 2)` | Tính số lần tắc bóng thành công mỗi 90 phút. |
| 68 | `players["interceptions_p90"] = np.round(players["interceptions"] / n90_actual, 2)` | Tính số lần đánh chặn mỗi 90 phút. |
| 70 | `players["overall_rating"] = players.apply(calculate_overall_rating, axis=1)` | Chạy hàm tạo điểm trên từng dòng để có nhãn `overall_rating`. |
| 71 | `return players` | Trả bảng đã có đặc trưng và hai nhãn phục vụ huấn luyện. |

## 9 check_matching

Kiểm tra cách ghép cầu thủ 2026 và in ứng viên gần đúng để xem thủ công. [Mở check_matching.py](../player_research/football_ml/src/data_processing/check_matching.py).

### Đọc bảng và chuẩn hóa tên

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import unicodedata` | Nạp thư viện chuẩn hóa ký tự Unicode. |
| 3 | `import pandas as pd` | Nạp Pandas để đọc hai bảng đầu vào 2026. |
| 4 | `from rapidfuzz import process, fuzz` | Nhập chức năng tìm và chấm điểm tên tương tự. |
| 6 | `from .dataset_paths import RAW_2026_DIR` | Lấy đường dẫn đến thư mục dữ liệu gốc 2026. |
| 9 | `raw = pd.read_csv(RAW_2026_DIR / "players_raw.csv")` | Đọc danh sách cầu thủ FIFA cần đối chiếu. |
| 10 | `std = pd.read_csv(RAW_2026_DIR / "player_standard_clean.csv")` | Đọc bảng thống kê tiêu chuẩn FBref sẽ dùng để đối chiếu. |
| 13 | `team_map = {` | Mở bảng đổi mã đội FIFA sang mã đội FBref. |
| 14 | `'ALG':'DZ', 'ARG':'AR', 'AUT':'AT', 'AUS':'AU', 'BIH':'BA',` | Đổi mã FIFA `ALG` sang mã FBref `DZ` và 4 cặp trên cùng dòng. |
| 15 | `'BEL':'BE', 'BRA':'BR', 'CAN':'CA', 'CIV':'CI', 'COL':'CO',` | Đổi mã FIFA `BEL` sang mã FBref `BE` và 4 cặp trên cùng dòng. |
| 16 | `'CPV':'CV', 'CUW':'CW', 'CZE':'CZ', 'DEU':'DE', 'ECU':'EC',` | Đổi mã FIFA `CPV` sang mã FBref `CV` và 4 cặp trên cùng dòng. |
| 17 | `'EGY':'EG', 'ENG':'ENG', 'ESP':'ES', 'FRA':'FR', 'GHA':'GH',` | Đổi mã FIFA `EGY` sang mã FBref `EG` và 4 cặp trên cùng dòng. |
| 18 | `'HRV':'HR', 'HAI':'HT', 'IRQ':'IQ', 'IRN':'IR', 'JPN':'JP',` | Đổi mã FIFA `HRV` sang mã FBref `HR` và 4 cặp trên cùng dòng. |
| 19 | `'KOR':'KR', 'MAR':'MA', 'MEX':'MX', 'NLD':'NL', 'NOR':'NO',` | Đổi mã FIFA `KOR` sang mã FBref `KR` và 4 cặp trên cùng dòng. |
| 20 | `'NZL':'NZ', 'PAN':'PA', 'PRT':'PT', 'PRY':'PY', 'QAT':'QA',` | Đổi mã FIFA `NZL` sang mã FBref `NZ` và 4 cặp trên cùng dòng. |
| 21 | `'SAU':'SA', 'SCO':'SCT', 'SWE':'SE', 'SEN':'SN', 'TUN':'TN',` | Đổi mã FIFA `SAU` sang mã FBref `SA` và 4 cặp trên cùng dòng. |
| 22 | `'TUR':'TR', 'USA':'US', 'URY':'UY', 'UZB':'UZ', 'ZAF':'ZA',` | Đổi mã FIFA `TUR` sang mã FBref `TR` và 4 cặp trên cùng dòng. |
| 23 | `'COD':'CD', 'CRO':'HR', 'GER':'DE', 'JOR':'JO', 'NED':'NL',` | Đổi mã FIFA `COD` sang mã FBref `CD` và 4 cặp trên cùng dòng. |
| 24 | `'PAR':'PY', 'POR':'PT', 'KSA':'SA', 'RSA':'ZA', 'SUI':'CH',` | Đổi mã FIFA `PAR` sang mã FBref `PY` và 4 cặp trên cùng dòng. |
| 25 | `'URU':'UY'` | Đổi mã FIFA `URU` sang mã FBref `UY`. |
| 26 | `}` | Đóng bảng đổi mã. |
| 29 | `def norm(s):` | Khai báo hàm chuẩn hóa một tên cầu thủ. |
| 30 | `s = str(s)` | Chuyển tên sang chuỗi. |
| 31 | `s = unicodedata.normalize("NFD", s)` | Tách chữ Unicode và các dấu đi kèm theo dạng NFD. |
| 32 | `s = "".join(` | Mở phép ghép lại các ký tự được giữ. |
| 33 | `c for c in s` | Duyệt từng ký tự trong tên. |
| 34 | `if unicodedata.category(c) != "Mn"` | Giữ ký tự khi nó không thuộc nhóm dấu `Mn`. |
| 35 | `)` | Đóng phép ghép chuỗi. |
| 36 | `return s.lower().strip()` | Trả tên chữ thường và bỏ khoảng trắng ở hai đầu. |

### Đếm kết quả ghép theo tên và đội

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 39 | `std_keys = {}` | Tạo từ điển tra tên FBref theo khóa tên và đội. |
| 41 | `for _, row in std.iterrows():` | Duyệt từng dòng thống kê chuẩn. Chỉ số dòng được bỏ qua. |
| 43 | `name = norm(row["player_name"])` | Chuẩn hóa tên FBref của dòng hiện tại. |
| 44 | `team = str(row["national_team"]).split()[0].upper()` | Lấy từ đầu tiên của mã đội trong nguồn FBref, chuyển thành chữ hoa. |
| 46 | `std_keys[(name, team)] = row["player_name"]` | Dùng tên chuẩn hóa và đội làm khóa, lưu tên FBref gốc làm giá trị. |
| 49 | `matched = 0` | Khởi tạo bộ đếm tổng số tên ghép theo hai quy tắc đầu. |
| 50 | `normal = 0` | Khởi tạo bộ đếm số tên ghép nguyên thứ tự. |
| 51 | `moved = 0` | Khởi tạo bộ đếm số tên ghép sau khi đổi thứ tự. |
| 52 | `unmatched = []` | Tạo danh sách giữ các ca chưa ghép để tìm tên gần đúng sau. |
| 55 | `for _, row in raw.iterrows():` | Duyệt từng cầu thủ trong danh sách FIFA. |
| 57 | `raw_name = norm(row["player_name"])` | Chuẩn hóa tên để so với từ điển FBref. |
| 58 | `raw_team = team_map.get(row["national_team"], "")` | Đổi mã đội FIFA sang khóa FBref. Dùng chuỗi rỗng nếu chưa có ánh xạ. |
| 61 | `if (raw_name, raw_team) in std_keys:` | Kiểm tra tên hiện tại khớp chính xác trong cùng đội. |
| 63 | `matched += 1` | Tăng tổng số khớp nếu tìm được khóa. |
| 64 | `normal += 1` | Tăng số khớp nguyên thứ tự. |
| 65 | `continue` | Chuyển sang cầu thủ tiếp theo để tránh đếm hai lần. |
| 68 | `parts = raw_name.split()` | Tách tên chuẩn hóa thành từng từ. |
| 70 | `if len(parts) >= 2:` | Kiểm tra tên có ít nhất hai từ để đổi thứ tự. |
| 72 | `moved_name = " ".join(` | Mở phép ghép lại tên bằng dấu cách. |
| 73 | `[parts[-1]] + parts[:-1]` | Đưa phần tử cuối lên đầu rồi nối các phần tử trước đó. |
| 74 | `)` | Đóng phép ghép tên. |
| 76 | `else:` | Xử lý trường hợp tên chỉ có một từ. |
| 78 | `moved_name = raw_name` | Dùng tên ban đầu cho tên một từ. |
| 81 | `if (moved_name, raw_team) in std_keys:` | Kiểm tra tên đã đổi thứ tự trong cùng đội. |
| 83 | `matched += 1` | Tăng bộ đếm tổng số khớp. |
| 84 | `moved += 1` | Tăng số khớp nhờ đổi thứ tự. |
| 85 | `continue` | Chuyển sang cầu thủ tiếp theo khi đã khớp. |
| 88 | `unmatched.append(` | Bắt đầu thêm một ca chưa khớp vào danh sách. |
| 89 | `(` | Mở bộ dữ liệu mô tả cầu thủ chưa khớp. |
| 90 | `row["player_name"],` | Giữ tên gốc để in báo cáo. |
| 91 | `row["national_team"],` | Giữ mã đội gốc để in báo cáo. |
| 92 | `raw_name,` | Lưu tên chuẩn hóa cho bước tìm gần đúng. |
| 93 | `raw_team` | Lưu mã đội dạng FBref để lọc ứng viên. |
| 94 | `)` | Đóng bộ dữ liệu của cầu thủ. |
| 95 | `)` | Đóng lệnh thêm ca chưa khớp. |
| 98 | `print("Normal:", normal)` | In số ca ghép nguyên thứ tự tên. |
| 99 | `print("Đưa tên cuối lên đầu:", moved)` | In số ca ghép sau khi đưa từ cuối lên đầu. |
| 100 | `print("Tổng match:", matched)` | In tổng hai loại ghép chính xác. |
| 101 | `print("Unmatched:", len(unmatched))` | In số dòng chưa ghép sau hai phép tra chính xác. |

### Tìm tên gần đúng và in gợi ý

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 104 | `print("\n==========================================")` | In dòng phân cách trước phần tìm gần đúng. |
| 105 | `print("FUZZY MATCH - 364 UNMATCHED")` | In tiêu đề có số 364 viết cố định. Số ca thực tế của lần chạy là giá trị ở dòng 101. |
| 106 | `print("==========================================")` | In dòng phân cách sau tiêu đề. |
| 109 | `for original_name, original_team, raw_name, raw_team in unmatched:` | Duyệt các ca chưa ghép, lấy tên và đội ở cả hai dạng lưu trước đó. |
| 111 | `candidates = [` | Mở danh sách ứng viên để tìm theo tên. |
| 112 | `name` | Lấy tên của ứng viên. |
| 113 | `for (name, team) in std_keys.keys()` | Duyệt các khóa tên và đội trong bảng FBref. |
| 114 | `if team == raw_team` | Chỉ giữ ứng viên có cùng mã đội với dòng FIFA. |
| 115 | `]` | Đóng danh sách ứng viên. |
| 118 | `if not candidates:` | Kiểm tra có ứng viên cùng đội hay không. |
| 120 | `print(` | Mở lệnh in cho trường hợp không có ứng viên. |
| 121 | `f"\n{original_name} \| {original_team}"` | Chuẩn bị dòng chứa tên và mã đội gốc. |
| 122 | `f"\n  -> KHONG CO DU LIEU FBREF"` | Thêm thông báo không tìm thấy ứng viên FBref cho mã đội đó. |
| 123 | `)` | Đóng lệnh in. |
| 125 | `continue` | Chuyển sang người tiếp theo vì danh sách ứng viên đang rỗng. |
| 128 | `parts = raw_name.split()` | Tách tên chuẩn hóa thành các từ để tạo thêm truy vấn. |
| 130 | `queries = [raw_name]` | Đưa tên chuẩn hóa gốc thành truy vấn đầu tiên. |
| 132 | `if len(parts) >= 2:` | Kiểm tra tên có đủ hai từ để thử đổi thứ tự. |
| 134 | `moved_name = " ".join(` | Mở phép nối từ thành chuỗi có dấu cách. |
| 135 | `[parts[-1]] + parts[:-1]` | Đưa từ cuối lên đầu, giữ thứ tự của các từ còn lại. |
| 136 | `)` | Đóng phép nối chuỗi. |
| 138 | `queries.append(moved_name)` | Thêm phiên bản đổi thứ tự vào danh sách truy vấn. |
| 141 | `best = None` | Đặt ứng viên tốt nhất ban đầu là chưa có. |
| 144 | `for query in queries:` | Duyệt các phiên bản tên cần thử. |
| 146 | `results = process.extract(` | Gọi RapidFuzz để lấy các kết quả gần đúng cho truy vấn. |
| 147 | `query,` | Truyền tên đang thử làm chuỗi truy vấn. |
| 148 | `candidates,` | Truyền danh sách tên ứng viên cùng đội. |
| 149 | `scorer=fuzz.WRatio,` | Dùng WRatio để tính điểm giống nhau. |
| 150 | `limit=3` | Lấy tối đa ba kết quả cho từng truy vấn. |
| 151 | `)` | Đóng lệnh tìm tên bằng RapidFuzz. |
| 153 | `for candidate, score, _ in results:` | Tách tên, điểm và bỏ qua chỉ số trả về của mỗi kết quả. |
| 155 | `if best is None or score > best[1]:` | Kiểm tra đây là kết quả đầu tiên hoặc có điểm cao hơn kết quả tốt nhất trước đó. |
| 157 | `best = (` | Bắt đầu lưu bộ thông tin của ứng viên tốt nhất. |
| 158 | `candidate,` | Lưu tên chuẩn hóa của ứng viên. |
| 159 | `score,` | Lưu điểm tương đồng. |
| 160 | `query` | Lưu cách viết truy vấn cho ra điểm đó. |
| 161 | `)` | Đóng bộ thông tin vừa lưu. |
| 164 | `candidate = best[0]` | Lấy tên ứng viên đứng đầu. |
| 165 | `score = best[1]` | Lấy điểm tương đồng của ứng viên. |
| 166 | `query_used = best[2]` | Lấy tên truy vấn đã tạo ra kết quả. |
| 168 | `fbref_name = std_keys[(candidate, raw_team)]` | Tra lại tên FBref gốc từ khóa chuẩn hóa và mã đội. |
| 171 | `print(` | Mở lệnh in thông tin cầu thủ đang đối chiếu. |
| 172 | `f"\n{original_name} \| {original_team}"` | Thêm tên và đội gốc vào đầu phần hiển thị. |
| 173 | `)` | Đóng lệnh in thông tin cầu thủ. |
| 175 | `print(` | Mở lệnh in ứng viên tốt nhất để xem thủ công. |
| 176 | `f"  -> {fbref_name}"` | In tên FBref gốc của ứng viên. |
| 177 | `f" \| score = {score:.1f}"` | In điểm giống nhau đến một chữ số thập phân. |
| 178 | `f" \| query = {query_used}"` | In chuỗi tên đã dùng khi tìm. |
| 179 | `)` | Đóng lệnh in. Bước kiểm tra này đưa ra gợi ý và không ghi vào master. |

## 10 print_unmatched_players

Đọc master 2026 và tạo báo cáo riêng về các dòng chưa ghép. [Mở print_unmatched_players.py](../player_research/football_ml/src/data_processing/print_unmatched_players.py).

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import pandas as pd` | Nạp Pandas để đọc bảng đã ghép và ghi CSV. |
| 3 | `from .dataset_paths import BASE_DIR, MASTER_2026_PATH, UNMATCHED_2026_PATH` | Lấy đường dẫn thư mục ML, master 2026 và CSV danh sách chưa ghép. |
| 6 | `REPORT_PATH = BASE_DIR / "report" / "UNMATCHED_PLAYERS_REPORT.md"` | Đặt vị trí lưu báo cáo Markdown trong `report/`. |
| 8 | `print("🚀 Đang nạp tệp Master Dataset...")` | In thông báo bắt đầu đọc file master. |
| 9 | `df = pd.read_csv(MASTER_2026_PATH)` | Nạp toàn bộ bảng master 2026. |
| 11 | `unmatched = df[df["is_matched"] == 0].copy()` | Lọc các dòng đánh dấu chưa ghép và tạo bản sao. |
| 13 | `print(f"\n==========================================")` | In dòng phân cách để dễ nhìn trên Terminal. |
| 14 | `print(f"📌 DANH SÁCH {len(unmatched)} CẦU THỦ CHƯA KHỚP (UNMATCHED)")` | In số cầu thủ chưa ghép bằng độ dài của bảng đã lọc. |
| 15 | `print(f"==========================================")` | Kết thúc phần tiêu đề bằng một dòng phân cách. |
| 17 | `unmatched.to_csv(UNMATCHED_2026_PATH, index=False, encoding='utf-8-sig')` | Ghi các dòng chưa ghép vào CSV trong `processed/`, bỏ chỉ số dòng. |
| 19 | `with open(REPORT_PATH, "w", encoding="utf-8") as f:` | Mở báo cáo Markdown để ghi UTF-8 và tự đóng file khi ra khỏi khối `with`. |
| 20 | `f.write(f"# 📋 Danh Sách {len(unmatched)} Cầu Thủ Chưa Khớp Dữ Liệu FBref\n\n")` | Ghi tiêu đề báo cáo với số dòng chưa ghép. |
| 21 | ``f.write("Dưới đây là toàn bộ danh sách cầu thủ có tên trong danh sách đăng ký World Cup 2026 (`players_raw.csv`) nhưng **chưa có dữ liệu thống kê chuyên môn trong FBref**:\n\n")`` | Ghi đoạn mô tả trước bảng. Điều kiện lọc ở dòng 11 xác định ca chưa ghép, chưa xác minh cầu thủ vắng mặt hoàn toàn trong nguồn. |
| 22 | `f.write("\| STT \| Tên Cầu Thủ \| Đội Tuyển \| CLB \| Vị Trí \| Tuổi \|\n")` | Ghi tiêu đề các cột của bảng Markdown. |
| 23 | `f.write("\| :---: \| :--- \| :---: \| :--- \| :---: \| :---: \|\n")` | Ghi hàng phân cách và căn lề cho bảng Markdown. |
| 25 | `for idx, row in enumerate(unmatched.iterrows(), 1):` | Duyệt từng dòng chưa ghép và đánh số thứ tự bắt đầu từ 1. |
| 26 | `r = row[1]` | Lấy dữ liệu cầu thủ từ cặp chỉ số và giá trị mà `iterrows()` trả về. |
| 27 | `f.write(f"\| {idx} \| **{r['player_name']}** \| {r['national_team']} \| {r['club']} \| {r['position']} \| {r['age']} \|\n")` | Ghi một dòng bảng gồm số thứ tự, tên, đội, CLB, vị trí và tuổi. |
| 29 | `print(f"\n✅ ĐÃ XUẤT THÀNH CÔNG TỆP CSV CẦU THỦ CHƯA KHỚP:")` | In thông báo đã tạo xong các file. |
| 30 | `print(f"  📍 Đường dẫn tệp CSV: {UNMATCHED_2026_PATH}")` | In nơi lưu CSV. |
| 31 | `print(f"  📍 Đường dẫn báo cáo MD: {REPORT_PATH}")` | In nơi lưu báo cáo Markdown. |

## 11 collect_players

Kiểm tra phản hồi HTTP từ FBref. Hai bước tạo master đọc các CSV có sẵn. [Mở collect_players.py](../player_research/football_ml/src/data_processing/collect_players.py).

| Dòng | Code | Giải thích |
| ---: | --- | --- |
| 1 | `import requests` | Nạp thư viện gửi yêu cầu HTTP. |
| 3 | `url = "https://fbref.com/en/comps/1/World-Cup-Stats"` | Chỉ định địa chỉ trang thống kê World Cup trên FBref. |
| 5 | `headers = {` | Mở từ điển thông tin đầu yêu cầu HTTP. |
| 6 | `"User-Agent": (` | Khai báo trường `User-Agent` để gửi cùng yêu cầu. |
| 7 | `"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "` | Thêm phần khai báo hệ điều hành vào chuỗi nhận diện trình duyệt. |
| 8 | `"AppleWebKit/537.36 (KHTML, like Gecko) "` | Thêm phần mô tả bộ máy trình duyệt. |
| 9 | `"Chrome/139.0.0.0 Safari/537.36"` | Thêm tên và phiên bản trình duyệt. Python tự nối ba chuỗi viết liền bên trong ngoặc. |
| 10 | `)` | Đóng biểu thức giá trị của `User-Agent`. |
| 11 | `}` | Đóng từ điển đầu yêu cầu. |
| 13 | `response = requests.get(url, headers=headers, timeout=20)` | Gửi yêu cầu GET với đầu yêu cầu đã tạo và timeout 20 giây. |
| 15 | `print("Status code:", response.status_code)` | In mã phản hồi HTTP để xem kết quả. |
| 17 | `if response.status_code == 200:` | Kiểm tra máy chủ có trả mã 200 hay không. |
| 18 | `print("Ket noi FBref thanh cong!")` | In thông báo thành công khi mã phản hồi là 200. |
| 19 | `else:` | Chuyển sang nhánh xử lý các mã phản hồi khác. |
| 20 | `print("Khong ket noi duoc FBref.")` | In thông báo kết nối không thành công khi mã khác 200. File chỉ kiểm tra phản hồi và không ghi CSV. |
