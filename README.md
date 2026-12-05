# Ước tính phát thải CO₂ của xe hạng nhẹ bằng hồi quy tuyến tính

[![CI](https://github.com/WonDeBuk/CSC14005-Lab01-Linear-Regression/actions/workflows/ci.yml/badge.svg)](https://github.com/WonDeBuk/CSC14005-Lab01-Linear-Regression/actions/workflows/ci.yml)

Đồ án Lab 01 môn **Nhập môn học máy (CSC14005)**, Khoa Công nghệ Thông tin, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM.

Dự án dự đoán lượng phát thải CO₂ (g/km) của xe hạng nhẹ **chỉ từ thông số thiết kế**: dung tích động cơ, số xi-lanh, nhiên liệu, nhóm thân xe, hộp số và hệ truyền động hybrid. Hồi quy tuyến tính được trình bày theo cả hai trường phái **Frequentist** (OLS, sai số chuẩn HC3, kiểm định t/F, t-test Nadeau–Bengio với hiệu chỉnh Holm) và **Bayesian** (hồi quy liên hợp Normal–Inverse-Gamma, credible interval, độ nhạy prior).

| | |
|---|---|
| Báo cáo | [`report/`](report/), biên dịch bằng `make report` |
| Ứng dụng | **[CO₂ Studio](https://d1dts9wd5j3er9.cloudfront.net)** ([`web/`](web/)) |
| Video demo | [YouTube](https://youtu.be/P593tugVoM8) |
| Dữ liệu | [`data/raw/FuelConsumptionCo2.csv`](data/raw/FuelConsumptionCo2.csv), mô tả ở [`data/README.md`](data/README.md) |
| Notebook | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), [`notebooks/02_models.ipynb`](notebooks/02_models.ipynb) |

## Kết quả chính

Chia dữ liệu 854 xe train và 213 xe test (`default_rng(42)`); CV 10-fold trên tập train. Mọi mô hình tuyến tính theo tham số.

| Mã | Mô hình | Số tham số | RMSE CV (g/km) | RMSE test (g/km) | R² test |
|----|---------|-----------:|---------------:|-----------------:|--------:|
| M1 | Hồi quy đơn theo dung tích động cơ | 2 | 30,16 ± 2,75 | 33,01 | 0,758 |
| M2 | M1 + số xi-lanh | 3 | 29,63 ± 2,69 | 32,46 | 0,766 |
| M3 | M2 + nhiên liệu, nhóm thân xe, hộp số | 16 | 23,80 ± 2,08 | 25,29 | 0,858 |
| M3h | M3 + cờ hybrid | 17 | 22,56 ± 2,29 | 24,08 | 0,871 |
| M4 | M3 + dung tích², dung tích × (diesel, E85) | 19 | 23,80 ± 2,12 | 25,43 | 0,856 |
| M4log | M4 trên log(CO₂), đổi ngược bằng Duan smearing | 19 | 23,76 ± 2,15 | 25,37 | 0,857 |
| M5 | Ridge trên biến M4 (λ = 3) | 19 | 23,80 ± 2,10 | 25,38 | 0,857 |
| M6 | Bayesian Normal–Inverse-Gamma trên biến M3h | 17 | 22,56 ± 2,29 | 24,08 | 0,871 |
| M8b | M3h + dung tích × (bán tải, van, hybrid) | 20 | 21,61 ± 2,29 | 22,61 | 0,886 |

Mốc phi tuyến Gaussian Process (chỉ để so sánh) đạt RMSE test 22,16 g/km. Bốn cột `FUELCONSUMPTION_*` bị loại vì CO₂ được quy đổi trực tiếp từ chúng (data leakage, R² ≈ 1). `pytest` khoá các số trong bảng trên.

## Cấu trúc repo

```
├── data/raw/              # dữ liệu gốc (1.067 xe, Canada 2014) và mô tả
├── notebooks/             # 01_eda: phân tích khám phá; 02_models: xây dựng và đánh giá mô hình
├── src/linreg/            # package Python: cấu hình, đặc trưng, mô hình, Bayes, suy diễn, đánh giá
├── scripts/               # analyze.py: sinh bảng và macro số liệu; plot_data.py: dữ liệu biểu đồ
├── tests/                 # kiểm tra pipeline và kết quả tham chiếu
├── report/                # báo cáo LaTeX (sections/, figures/, tables/, references.bib)
├── web/                   # ứng dụng CO₂ Studio: React + TypeScript + three.js
├── infra/                 # Terraform: S3 riêng tư + CloudFront
├── Makefile               # các lệnh tái lập kết quả
└── requirements.txt       # môi trường Python
```

## Cài đặt

Yêu cầu Python ≥ 3.10. Muốn biên dịch báo cáo cần TeX Live (pdfLaTeX, gói `vntex`); muốn chạy ứng dụng cần Node.js 22.

```bash
git clone https://github.com/WonDeBuk/CSC14005-Lab01-Linear-Regression.git
cd CSC14005-Lab01-Linear-Regression
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install                                         # hoặc: pip install -r requirements.txt
make test
```

## Tái lập kết quả

| Lệnh | Việc làm |
|------|----------|
| `make test` | Chạy test, kiểm tra kết quả tham chiếu |
| `make train` | Huấn luyện 9 mô hình, ghi `models/` (không commit) |
| `make analyze` | Chạy lại toàn bộ kiểm định, sinh `report/tables/*.tex` và `numbers.tex` |
| `make figures` | Sinh dữ liệu biểu đồ vào `report/figures/data/` |
| `make report` | Biên dịch `report/main.pdf` |
| `make notebooks` | Chạy lại hai notebook (khoảng 10 phút) |
| `make all` | `test` → `analyze` → `figures` → `report` |

Mọi số trong báo cáo được nạp từ macro trong `report/tables/numbers.tex`, không gõ tay; mọi thứ ngẫu nhiên dùng seed 42.

Ví dụ suy diễn trên tập train (OLS, sai số chuẩn HC3):

```python
import pandas as pd
from linreg.data import load_dataset
from linreg.inference import fit_ols, partial_f_test

ds = load_dataset()
train = pd.concat([ds.X_train, ds.y_train], axis=1)
print(fit_ols(train, "M3h").summary())        # t-test từng hệ số, KTC 95%
print(partial_f_test(train, "M3", "M3h"))     # F từng phần cho mô hình lồng nhau
```

## Ứng dụng CO₂ Studio

Người dùng chọn thân xe, dung tích, số xi-lanh, nhiên liệu, hộp số và hybrid. Mô hình M3h hoặc M8b tính CO₂ ngay trên trình duyệt, kèm khoảng tin cậy và khoảng dự đoán 95%, R² và RMSE của mô hình, vị trí trong đội xe 2014, phần đóng góp của từng yếu tố và cảnh báo ngoại suy. Hệ số được xuất từ Python bằng `make export` vào `web/public/model.json`, nên ứng dụng không cần máy chủ.

```bash
make export && cd web && npm install && npm run dev
```

Triển khai lên AWS bằng Terraform trong [`infra/`](infra/): bucket S3 riêng tư, CloudFront với Origin Access Control và HTTPS.

```bash
make web
cd infra && terraform init && terraform apply
```

## Bài nộp

| Hạng mục | Vị trí |
|----------|--------|
| Dữ liệu | [`data/raw/`](data/raw/) (nguồn: Natural Resources Canada, Open Government Licence – Canada) |
| Mã nguồn | repo này (public) |
| Môi trường | [`requirements.txt`](requirements.txt), [`web/package.json`](web/package.json) |
| Báo cáo PDF | `report/main.pdf` (biên dịch bằng `make report`) |
| Video demo ứng dụng | [YouTube](https://youtu.be/P593tugVoM8), cũng ghi trong chương 7 của báo cáo |

## Thành viên

Giảng viên hướng dẫn: Thầy Bùi Tiến Lên, Thầy Võ Nhật Tân.

| MSSV | Họ tên | Mô hình phụ trách |
|------|--------|-------------------|
| 24127020 | Nguyễn Thành Đạt | M1, M2 |
| 24127039 | Phan Quang Hiệp | M3, M3h |
| 24127183 | Trần Duy Khang | M4, M4log |
| 24127500 | Nguyễn Đại Phúc | M5 |
| 24127508 | Lê Nho Duy Phước | M6, M8b |

## Sử dụng công cụ AI

Nhóm dùng AI coding agent (Claude Code) để hỗ trợ viết code và soạn nháp. Quy tắc làm việc với AI nằm trong [`AGENTS.md`](AGENTS.md): AI không tự viết hoàn chỉnh phần phân tích, diễn giải hay kết luận; thành viên nhóm kiểm tra và viết lại các phần này; không bịa số liệu hay trích dẫn.

## Nguồn dữ liệu và giấy phép

- Dữ liệu: *Fuel Consumption Ratings 2014*, Natural Resources Canada, phân phối lại theo [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).
- Mẫu xe 3D: [Kenney Car Kit](https://kenney.nl/assets/car-kit) (CC0).
- Công thức trong ứng dụng: [MathJax](https://www.mathjax.org) 3 (Apache-2.0), đóng gói cùng ứng dụng, không tải từ CDN.
