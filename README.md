# Data-Efficient Counterfactual Acquisition Learning (DECAL)
**Bài tập lớn Nhập môn Học máy và Khai phá dữ liệu – IT3190**

## Thành viên nhóm

| Họ và tên | MSSV |
|---|---|
| Phạm Duy Nguyên Lâm | 202400055 |
| Đinh Thái Sơn | 202416746 |
| Nguyễn Quý Trung | 202416756 |

## Giới thiệu thuật toán
DECAL là thuật toán học chủ động theo lô (batch active learning), kết hợp predictive entropy với một mạng phân loại phụ được học online để lựa chọn các mẫu có khả năng cải thiện mô hình. Với batch mới $A$ và tập train đã gán nhãn trước round đó $R$, utility của từng mẫu $i \in A$ là $u_i = CE_R(W'_{A\setminus\{i\}}) - CE_R(W'_A)$. Mỗi $W'$ là một bước SGD ảo trên tầng tuyến tính cuối, lần lượt dùng toàn bộ batch hoặc toàn bộ batch bỏ mẫu $i$; đánh giá trên toàn bộ $R$, không chia batch mới thành hai nửa ngẫu nhiên. Các utility dương được gán nhãn 1, các utility còn lại gán nhãn 0 để huấn luyện mạng phụ bằng binary cross-entropy. Xác suất cải thiện dự đoán bởi mạng này điều chỉnh phân phối entropy ở round tiếp theo mà không huấn luyện lại task classifier để tính utility.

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
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-target sign --ocil-virtual-lr 0.01 --device auto --output results/decal_mnist_full_batch_loo
```

### DECAL với entropy top-k

`--ocil-prior entropy-topk` giới hạn candidate vào 100 mẫu có entropy cao nhất. Trong warm-up, lấy mẫu theo entropy trong nhóm này; sau warm-up, lấy mẫu không hoàn lại theo xác suất `C(x, D_r)` của classifier trong nhóm đó. Chế độ này dùng trực tiếp xác suất classifier, không áp dụng `--ocil-floor`, `--ocil-guidance-power` hoặc `--ocil-exploration`.

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy-topk --ocil-top-k 100 --ocil-target sign --ocil-virtual-lr 0.01 --device auto --output results/decal_mnist_entropy_topk
```

### CIFAR-10
Chạy DECAL với ResNet, 500 nhãn ban đầu, 500 nhãn mỗi vòng và ngân sách 5.000 nhãn:

```
python scripts/run_experiments.py --data CIFAR10 --model resnet --algorithms decal --seeds 0 1 2 --nStart 500 --nQuery 500 --nEnd 5000 --trunc -1 --aug 1 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-target sign --ocil-virtual-lr 0.01 --device auto --output results/decal_cifar10_full_batch_loo
```

### Chạy các phương pháp đối chứng

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms rand entropy bald badge coreset --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --device auto --output results/baselines_mnist
```

### Ablation DECAL w/o Classifier

Chạy DECAL cùng ablation trên cùng seed và cấu hình. `--ocil-guidance-power 0` khiến DECAL chuẩn dùng trọng số guidance bằng 1; ablation bỏ hẳn acquisition classifier và dùng entropy cùng exploration sau warm-up.

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal decal-no-classifier --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-guidance-power 0 --ocil-warmup-rounds 3 --ocil-exploration 0.1 --device auto --output results/decal_classifier_ablation_mnist
```

```
python scripts/run_experiments.py --data CIFAR10 --model resnet --algorithms decal decal-no-classifier --seeds 0 1 2 --nStart 500 --nQuery 500 --nEnd 5000 --trunc -1 --aug 1 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-guidance-power 0 --ocil-warmup-rounds 3 --ocil-exploration 0.1 --device auto --output results/decal_classifier_ablation_cifar10
```

## 3. Kết quả
Kết quả mỗi lần chạy được lưu trong thư mục `results/`, bao gồm:

- `metrics.csv`: độ chính xác, ngân sách nhãn và thời gian tính toán theo từng vòng.
- `acquisition_history.json`: thống kê đóng góp và quá trình học của mạng phân loại phụ đối với DECAL chuẩn (ablation không tạo file này).
- `config.json`: cấu hình thực nghiệm.
- `checkpoint.pt`: trạng thái mô hình để tiếp tục thực nghiệm.
