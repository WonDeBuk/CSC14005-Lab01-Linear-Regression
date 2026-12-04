# Notebooks

| Notebook | Nội dung |
|----------|----------|
| [`01_eda.ipynb`](01_eda.ipynb) | Phân tích khám phá dữ liệu từ đầu: đơn vị quan sát và cặp xe flex-fuel, chất lượng dữ liệu, kiểm toán data leakage `FUELCONSUMPTION_*`, tách tập test trước khi xem quan hệ với mục tiêu, phân phối CO₂, quan hệ đặc trưng–mục tiêu, phương sai thay đổi, đa cộng tuyến và nhiễu lẫn ở E85, phần dư bất thường (hybrid, xe hiệu năng cao). |
| [`02_models.ipynb`](02_models.ipynb) | Xây dựng và đánh giá 9 mô hình của báo cáo (M1, M2, M3, M3h, M4, M4log, M5, M6, M8b) cùng mốc phi tuyến Gaussian Process: 10-fold CV, t-test Nadeau–Bengio + Holm, độ nhạy `GroupKFold`, chọn mô hình dự đoán theo quy tắc 1-SE (M8b); suy diễn trên M3h với HC3, bootstrap, kiểm định Wald theo khối, so sánh 78 cặp flex-fuel, chẩn đoán phần dư; Bayesian M6 (Normal–Inverse-Gamma) và độ nhạy prior; đánh giá một lần trên test, độ phủ khoảng dự đoán, kiểm tra lại các phát hiện post hoc trên test. |

`01_eda.ipynb` chỉ đọc `data/raw/FuelConsumptionCo2.csv` và không gọi package `linreg`. `02_models.ipynb` dùng `linreg` (đặc trưng, định nghĩa mô hình, công thức statsmodels) để khớp số với báo cáo. Cả hai dùng cùng quy tắc chia train/test của dự án (`default_rng(42)`, 854/213). `02_models.ipynb` chạy khoảng 5–10 phút (Gaussian Process trong CV và bootstrap 2.000 lần). Các ô **Nhận xét** là bản nháp, đánh dấu `TODO(review)` để thành viên đọc lại (quy tắc 1, `AGENTS.md`).

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_models.ipynb
```
