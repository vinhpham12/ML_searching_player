# Đánh giá Random Forest trên World Cup 2022

Các tệp trong `raw/` lấy từ [FIFA World Cup 2022 Player Data, phiên bản 4](https://www.kaggle.com/datasets/swaptr/fifa-world-cup-2022-player-data) do swaptr đăng trên Kaggle. Nguồn thống kê gốc là [FBref](https://fbref.com/en/comps/1/2022/stats/2022-World-Cup-Stats). Kaggle ghi giấy phép là “Database: Open Database, Contents: © Original Authors”.

Chạy từ thư mục gốc dự án:

```bash
uv sync --locked
uv run --locked python player_research/football_ml/src/build_world_cup_2022_dataset.py
uv run --locked python player_research/football_ml/src/decision_tree.py --no-plot
```

Bỏ `--no-plot` để xem biểu đồ trong môi trường có giao diện. Script tạo dữ liệu ghép trong `players_master_dataset_2022.csv`. Kết quả dự đoán từng cầu thủ và sai số tuyệt đối nằm trong [world_cup_2022_predictions.csv](../../report/world_cup_2022_predictions.csv). MAE, RMSE và R² được in khi chạy.

Hai bộ dữ liệu dùng chung công thức tính chỉ số mỗi 90 phút và `overall_rating`. Chiều cao được bỏ khỏi đầu vào vì nguồn 2022 không có cột này. Tập phát triển 2026 loại các dòng chưa ghép và các dòng trùng khóa cầu thủ FBref trong cùng đội trước khi chia 80/20. GridSearchCV chọn tham số trên phần train năm 2026. Toàn bộ dữ liệu 2022 chỉ được đưa vào khi tính kết quả đánh giá ngoài.

Điểm tham chiếu trên 2022 được tính bằng công thức của dự án. Các chỉ số đánh giá thể hiện mức độ mô hình tái tạo công thức trên một kỳ World Cup khác.
