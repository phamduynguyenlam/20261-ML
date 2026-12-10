# Data-Efficient Counterfactual Acquisition Learning (DECAL)
**Bài tập lớn Nhập môn Học máy và Khai phá dữ liệu – IT3190**

## Thành viên nhóm

| Họ và tên | MSSV |
|---|---|
| Phạm Duy Nguyên Lâm | 202400055 |
| Đinh Thái Sơn | 202416746 |
| Nguyễn Quý Trung | 202416756 |

## Giới thiệu thuật toán
DECAL là thuật toán học chủ động theo lô (batch active learning), kết hợp predictive entropy với một mạng phân loại phụ được học online để lựa chọn các mẫu có khả năng cải thiện mô hình. Sau mỗi vòng truy vấn nhãn, thuật toán chia batch thành hai tập và sử dụng virtual leave-one-out trên tầng tuyến tính cuối để đo đóng góp của từng mẫu thông qua chênh lệch cross-entropy giữa cập nhật đầy đủ $W'*A$ và cập nhật loại bỏ mẫu $W'*{A\setminus{i}}$. Các mẫu có đóng góp dương được gán nhãn 1, các mẫu còn lại được gán nhãn 0 để huấn luyện mạng phân loại phụ bằng binary cross-entropy. Xác suất cải thiện dự đoán bởi mạng này được dùng để điều chỉnh phân phối lấy mẫu dựa trên entropy ở vòng tiếp theo mà không cần thêm nhãn validation hay huấn luyện lại mô hình chính để tính đóng góp.

## 1. Cài đặt
Yêu cầu Python 3.10 trở lên, PyTorch và torchvision tương thích.

```
git clone https://github.com/phamduynguyenlam/20261-ML.git
cd 20261-ML
conda create -n prjml python=3.11 -y
conda activate prjml
python -m pip install -r requirements.txt
```
Dataset được tự động tải về thư mục `data/`. Sử dụng `--device auto` để tự động chọn GPU nếu có, hoặc CPU nếu không.

## 2. Chạy thực nghiệm
Tên thuật toán trong mã nguồn và CLI là `decal`; các tham số cấu hình hiện giữ tiền tố `--ocil-` để tương thích.

### MNIST
Chạy DECAL với MLP, 100 nhãn ban đầu, 20 nhãn mỗi vòng, ngân sách 500 nhãn và pool 10.000 mẫu:

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-target sign --ocil-virtual-lr 0.01 --ocil-loo-repeats 3 --device auto --output results/decal_mnist
```

### CIFAR-10
Chạy DECAL với ResNet, 500 nhãn ban đầu, 500 nhãn mỗi vòng và ngân sách 5.000 nhãn:

```
python scripts/run_experiments.py --data CIFAR10 --model resnet --algorithms decal --seeds 0 1 2 --nStart 500 --nQuery 500 --nEnd 5000 --trunc -1 --aug 1 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-target sign --ocil-virtual-lr 0.01 --ocil-loo-repeats 3 --device auto --output results/decal_cifar10
```

### Chạy các phương pháp đối chứng

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms rand entropy bald badge coreset --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --device auto --output results/baselines_mnist
```

## 3. Kết quả
Kết quả mỗi lần chạy được lưu trong thư mục `results/`, bao gồm:

- `metrics.csv`: độ chính xác, ngân sách nhãn và thời gian tính toán theo từng vòng.
- `acquisition_history.json`: thống kê đóng góp và quá trình học của mạng phân loại phụ đối với DECAL.
- `config.json`: cấu hình thực nghiệm.
- `checkpoint.pt`: trạng thái mô hình để tiếp tục thực nghiệm.
