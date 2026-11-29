# Store Sales Forecasting

## Làm việc trong hai notebook có sẵn

1. Mở [notebooks/eda.ipynb](notebooks/eda.ipynb) để đọc, kiểm tra và phân tích dữ liệu bằng bảng, biểu đồ.
2. Mở [notebooks/baseline.ipynb](notebooks/baseline.ipynb) để huấn luyện baseline trung bình và LightGBM, so sánh RMSLE trên 16 ngày validation, fit lại và tạo file nộp Kaggle.

Trong mỗi notebook, chọn **Select Kernel → Python Environments** và Python trong `.venv` của dự án, xem các tham số trong ô cấu hình rồi chọn **Run All**. Các notebook dùng ba file `train.csv`, `test.csv`, `sample_submission.csv` trong `data/raw`.

Sau khi `baseline.ipynb` chạy xong, các file dự đoán nằm tại:

* `outputs/submissions/submission.csv`: baseline trung bình theo cửa hàng, nhóm hàng và thứ trong tuần.
* `outputs/submissions/submission_lightgbm.csv`: mô hình LightGBM.

Tải file CSV muốn đánh giá lên [trang cuộc thi Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting). Các bước tạo đặc trưng, huấn luyện, đánh giá và xuất kết quả hiện trong từng ô của `baseline.ipynb`; các module Python cung cấp hàm dùng chung. Phần LSTM vẫn là mục để triển khai sau.

## Chạy từ terminal (tùy chọn)

Mở PowerShell tại thư mục dự án `UET_INT3405E_05_15-Store-Sales-Forcasting`. Môi trường `.venv` đã được chuẩn bị trên máy này. Nếu thiết lập trên máy khác, tạo môi trường và cài thư viện trước:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chạy một lệnh để đăng nhập Kaggle, tải các CSV còn thiếu và tạo dự đoán:

```powershell
.\.venv\Scripts\python.exe generate_submission.py --login --download
```

Nếu đã có thông tin xác thực Kaggle được cấu hình sẵn, có thể bỏ `--login`. Khi đủ CSV trong `data/raw`, script dùng dữ liệu có sẵn.

Script dùng baseline trung bình `log1p(sales)` trong 112 ngày gần nhất theo cửa hàng, nhóm hàng và thứ trong tuần. File kết quả nằm tại **`outputs/submissions/submission.csv`**; dùng file này để nộp trên [trang cuộc thi Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting). Script kiểm tra cột `id,sales`, thứ tự ID, số dòng và dự đoán không âm trước khi thay thế file kết quả. File `submission.csv` cũ ở thư mục gốc được giữ nguyên.

Baseline chỉ cần ba file `train.csv`, `test.csv`, `sample_submission.csv` trong `data/raw`. Tùy chọn `--login` yêu cầu nhập token trong terminal; ký tự nhập được ẩn. Token đăng nhập chỉ dùng trong tiến trình đang chạy, nên đăng nhập và tải dữ liệu được thực hiện trong cùng lệnh.

Bạn có thể cần tham gia và chấp nhận quy định của cuộc thi trên Kaggle. Cách khác là tải dữ liệu tại [tab Data](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data), giải nén các CSV vào `data/raw`, rồi chạy không cần mạng:

```powershell
.\.venv\Scripts\python.exe generate_submission.py
```

Để đánh giá RMSLE trên 16 ngày cuối của tập train trước khi fit lại toàn bộ train và xuất dự đoán:

```powershell
.\.venv\Scripts\python.exe generate_submission.py --validate
```

Có thể đăng nhập, tải dữ liệu và đánh giá trong cùng một lệnh:

```powershell
.\.venv\Scripts\python.exe generate_submission.py --login --download --validate
```

Các tùy chọn khác: `--data-dir` để chọn thư mục CSV, `--output` để chọn file kết quả và `--lookback-days` để đổi cửa sổ lịch sử; xem `--help` để biết chi tiết.

## Chi tiết mô hình LightGBM

Trong `notebooks/baseline.ipynb`, các ô lần lượt thực hiện đọc dữ liệu, chia validation, đánh giá baseline, tạo đặc trưng, huấn luyện LightGBM, so sánh RMSLE, xem độ quan trọng đặc trưng, fit lại và lưu kết quả. Các hàm dùng chung được import từ `train_lightgbm.py` và `sales_features.py`.

Validation gồm 16 ngày cuối của train. Mô hình dừng sớm sau 80 vòng không cải thiện trên validation và dùng số vòng học đã chọn khi fit lại để dự đoán test. Target được biến đổi bằng `log1p(sales)`. Đặc trưng gồm cửa hàng, nhóm hàng, lịch, khuyến mãi, doanh số trễ và thống kê cửa sổ lịch sử. Độ trễ tính theo ngày thực để các ngày thiếu không làm lệch lịch; đặc trưng doanh số chỉ dùng thông tin đã biết khi bắt đầu dự báo 16 ngày.

Các file kết quả chính:

* `outputs/submissions/submission_lightgbm.csv`: file dự đoán để tải lên Kaggle.
* `outputs/models/lightgbm.txt`: mô hình LightGBM đã fit lại.
* `outputs/metrics/lightgbm.json`: báo cáo đánh giá trên validation.
* `outputs/metrics/lightgbm_feature_importance.csv`: độ quan trọng của đặc trưng trong mô hình validation.
* `outputs/predictions/lightgbm_validation.csv`: doanh số thực và dự đoán trên validation.

Mặc định lấy các dòng mục tiêu trong 730 ngày gần nhất để huấn luyện; toàn bộ lịch sử có sẵn vẫn được dùng để tra đặc trưng quá khứ. Các mặc định khác: tối đa 1.500 vòng học, learning rate `0.05`, `num_leaves=63`, 4 luồng và seed `42`. Có thể chỉnh các giá trị này trong ô cấu hình của notebook. RMSLE validation là kết quả trên phần dữ liệu giữ lại ở máy, có thể khác điểm Kaggle.

Nếu muốn chạy từ terminal, dùng script với cùng quy trình:

```powershell
.\.venv\Scripts\python.exe train_lightgbm.py
```

Để thử với ít dữ liệu và ít vòng học hơn:

```powershell
.\.venv\Scripts\python.exe train_lightgbm.py --train-days 365 --n-estimators 800
```

Khi chưa có dữ liệu, thêm `--login --download` vào lệnh chạy script để đăng nhập và tải các CSV còn thiếu trong cùng tiến trình. Dùng `--data-dir` để chọn thư mục CSV, `--output` để đổi nơi lưu submission và `--artifacts-dir` để đổi thư mục lưu mô hình/báo cáo/dự đoán validation; xem `--help` để biết các tham số khác.

## Data Inspection — 2026-11-13

The inspection below records a verification of local CSV files performed on 2026-11-13. It describes that dataset snapshot, not whether `data/raw` exists in the current checkout. Numeric fields were inferred from CSV contents, and dates follow the ISO format `YYYY-MM-DD`.

## Input Files

| File | Size (rows × columns; bytes) | Columns & Meanings | Types / Notable Ranges |
| --- | --- | --- | --- |
| `train.csv` | 3,000,888 × 6; 121,800,373 | `id` row ID; `date` date; `store_nbr` store number; `family` product family; `sales` sales; `onpromotion` number of promoted items | id, store, promotion: integers; sales: float. Dates 2013-01-01–2017-08-15; store 1–54; sales 0–124,717; promotion 0–741. |
| `test.csv` | 28,512 × 5; 1,022,269 | `id`, `date`, `store_nbr`, `family`, `onpromotion` — same as train, without the `sales` target label | Dates 2017-08-16–2017-08-31; store 1–54; promotion 0–646. |
| `transactions.csv` | 83,488 × 3; 1,552,637 | `date`, `store_nbr`, `transactions` — transaction count by store/date | Integers; dates 2013-01-01–2017-08-15; store 1–54; transactions 5–8,359. |
| `stores.csv` | 54 × 5; 1,387 | `store_nbr` store number; `city`, `state` location; `type` store type; `cluster` store cluster | store 1–54; cluster 1–17; type has 5 values. |
| `oil.csv` | 1,218 × 2; 20,580 | `date`; `dcoilwtico` WTI oil price | Float oil price 26.19–110.62; 43 missing `dcoilwtico` values. Dates 2013-01-01–2017-08-31. |
| `holidays_events.csv` | 350 × 6; 22,309 | `date`; `type` event type; `locale` geographic scope; `locale_name` local name; `description` description; `transferred` whether the event was transferred | `transferred` boolean; remaining fields are date/string. Dates 2012-03-02–2017-12-26. |
| `sample_submission.csv` | 28,512 × 2; 342,153 | `id`; `sales` sample prediction value | id integer; sales float, currently all set to 0. |

None of the input files contain completely duplicate rows or missing values other than the 43 oil price values. All verified keys are unique and non-missing:

* `train.csv`, `test.csv`: `id`; and business key `(date, store_nbr, family)`.
* `transactions.csv`: `(date, store_nbr)`.
* `stores.csv`: `store_nbr`; `oil.csv`: `date`.
* `holidays_events.csv`: `(date, type, locale, locale_name, description)`. Individual dates are not keys because multiple events can occur on the same day.
* `sample_submission.csv`: `id`.

Train has 1,684 days and test has 16 days; both contain all 54 stores × 33 product families for every day. The train and test date ranges are contiguous and non-overlapping. Train lacks the dates 2013–2016 for Christmas (December 25th); these are holidays with no records in the source. `transactions.csv` has 83,488 valid date/store keys but does not cover every date/store combination; do not infer that a missing combination equals 0 transactions. The events and oil files are also not dense daily calendar tables (oil prices skip many days, such as weekends).

## Submission & Merge Key Checks

* `sample_submission.csv` has the exact columns and order `id,sales`, with 28,512 rows.
* The `id` sequence of the sample submission matches `test.csv` line by line, not just as a set of values. Test IDs start immediately after train: train `0–3,000,887`, test `3,000,888–3,029,399`.
* `store_nbr` values in train, test, and transactions are all present in `stores.csv`.
* When merging data, use the key `(date, store_nbr, family)` for train/test and `(date, store_nbr)` for transactions. Merge events according to their matching geographic scope; aggregate/create event features prior to merging so that multiple events on the same day do not duplicate prediction rows. For oil, retain missing values until deciding on an imputation strategy based on the training data.
* `sales=0` in the sample submission is merely a template value, not an actual prediction. Preserve the test set's ID order when generating the final submission file.
