# World Cup Player Research

Dự án hợp nhất thống kê cầu thủ World Cup, dự đoán vị trí bằng Random Forest và chấm điểm cầu thủ bằng SVR. [Yêu cầu bài thi cuối kỳ](docs/yeu-cau-bai-thi.jpg).

## Chạy từ thư mục gốc

Cài [uv](https://docs.astral.sh/uv/getting-started/installation/) và đồng bộ môi trường Python 3.12:

```bash
uv sync --locked --python 3.12
```

Chạy lại phần hợp nhất dữ liệu, sau đó huấn luyện và đánh giá:

```bash
uv run --locked python -m player_research.football_ml.src.data_processing.build_master_dataset
uv run --locked python -m player_research.football_ml.src.data_processing.build_world_cup_2022_dataset
uv run --locked python -m player_research.football_ml.src.training.train_pipeline --no-plot
```

Hai bảng master đã có sẵn trong kho mã nguồn, nên có thể chạy thẳng lệnh cuối nếu dữ liệu đầu vào chưa thay đổi. Bỏ `--no-plot` để mở biểu đồ trong môi trường có giao diện.

Random Forest phân loại bốn vị trí `GK`, `DF`, `MF`, `FW` từ 25 đặc trưng số. Bộ đầu vào loại `position`, `position_group`, `overall_rating` và các thống kê thủ môn vốn được điền theo vị trí gốc trong dữ liệu. Vị trí gốc được giữ làm nhãn phân loại.

SVR nhận cùng các thống kê đã chuẩn hóa và vị trí do Random Forest dự đoán, được mã hóa one-hot. Tập huấn luyện được chia 5 fold. Vị trí của mỗi cầu thủ được dự đoán bằng Random Forest huấn luyện trên bốn fold còn lại. SVR học điểm tham chiếu `overall_rating` do công thức của nhóm tạo.

Cả hai bước được kiểm thử trên phần giữ lại của World Cup 2026 và toàn bộ 680 cầu thủ World Cup 2022. Script in Accuracy và Macro F1 cho phân loại, cùng MAE, RMSE và R² cho chấm điểm. [Tệp kết quả 2022](player_research/football_ml/report/world_cup_2022_predictions.csv) chứa vị trí tham chiếu, vị trí dự đoán và điểm của từng cầu thủ.

## Các tệp chính

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| [src/data_processing](player_research/football_ml/src/data_processing/) | Thu thập, ghép và kiểm tra dữ liệu, tính đặc trưng, xác định các cột đầu vào cho mô hình. |
| [src/training](player_research/football_ml/src/training/) | `random_forest.py` phân loại vị trí, `svr.py` chấm điểm và `train_pipeline.py` nối hai mô hình để huấn luyện và kiểm thử. |
| [data/world_cup_2026](player_research/football_ml/data/world_cup_2026/) | [raw](player_research/football_ml/data/world_cup_2026/raw/) chứa danh sách FIFA và các bảng thống kê đầu vào. [processed](player_research/football_ml/data/world_cup_2026/processed/) chứa bảng master và bảng cầu thủ chưa ghép. |
| [data/world_cup_2022](player_research/football_ml/data/world_cup_2022/) | [raw](player_research/football_ml/data/world_cup_2022/raw/) chứa các bảng Kaggle. [processed](player_research/football_ml/data/world_cup_2022/processed/) chứa bảng master dùng để kiểm thử ngoài. |
| [football_ml/report](player_research/football_ml/report/) | Dự đoán từng cầu thủ 2022, danh sách cầu thủ 2026 chưa ghép và báo cáo thống kê HTML. |
| [docs/archive](docs/archive/) | Báo cáo công việc từ các giai đoạn trước. |

Để tạo lại [báo cáo cầu thủ chưa ghép](player_research/football_ml/report/UNMATCHED_PLAYERS_REPORT.md) từ bảng master 2026:

```bash
uv run --locked python -m player_research.football_ml.src.data_processing.print_unmatched_players
```
