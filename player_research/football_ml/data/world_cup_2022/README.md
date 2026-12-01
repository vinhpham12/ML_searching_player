# Đánh giá Random Forest và SVR trên World Cup 2022

Các tệp trong `raw/` lấy từ [FIFA World Cup 2022 Player Data, phiên bản 4](https://www.kaggle.com/datasets/swaptr/fifa-world-cup-2022-player-data) do swaptr đăng trên Kaggle. Nguồn thống kê gốc là [FBref](https://fbref.com/en/comps/1/2022/stats/2022-World-Cup-Stats). Kaggle ghi giấy phép là “Database: Open Database, Contents: © Original Authors”.

Xem [hướng dẫn chạy ở thư mục gốc](../../../../README.md#chạy-từ-thư-mục-gốc). Script hợp nhất tạo [processed/players_master_dataset_2022.csv](processed/players_master_dataset_2022.csv). [Kết quả dự đoán](../../report/world_cup_2022_predictions.csv) chứa vị trí do Random Forest dự đoán, điểm do SVR dự đoán và sai số tuyệt đối của từng cầu thủ.

Hai bộ dữ liệu dùng chung công thức tính chỉ số mỗi 90 phút và `overall_rating`. Chiều cao được bỏ khỏi đầu vào vì nguồn 2022 không có cột này. Tập phát triển 2026 loại các dòng chưa ghép và các dòng trùng khóa cầu thủ FBref trong cùng đội trước khi chia 80/20 theo tỷ lệ vị trí. Toàn bộ dữ liệu 2022 chỉ dùng để kiểm thử ngoài.

Accuracy và Macro F1 đo kết quả phân loại vị trí. MAE, RMSE và R² đo mức độ điểm SVR tái tạo công thức của dự án trên một kỳ World Cup khác.
