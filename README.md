# Thực nghiệm Active Learning

So sánh Random (`rand`), Entropy (`entropy`), CoreSet (`coreset`) và BADGE
(`badge`) trên cùng dữ liệu, tập nhãn ban đầu và seed.
Mã nguồn phát triển từ [BADGE](https://github.com/JordanAsh/badge),
[bài báo ICLR 2020](https://arxiv.org/abs/1906.03671).

## Cài đặt

Python 3.10+ và PyTorch/torchvision tương thích nhau. Laptop có thể chạy CPU;
trên Kaggle bật GPU rồi chọn `--device cuda`. Cài bản PyTorch phù hợp phần cứng
trước khi cài các thư viện còn lại nếu cần.

```sh
python -m pip install -r requirements.txt
```

## Chạy thử

```sh
python run.py --data MNIST --model mlp --alg badge --seed 0 --device cpu --trunc 500 --nStart 100 --nQuery 50 --nEnd 200 --rounds 1 --max-epochs 2 --output results/smoke
```

Dataset được tự tải vào `--path` (mặc định `data/`). FashionMNIST, SVHN,
CIFAR10 cũng được hỗ trợ. ResNet/VGG dùng ảnh 3 kênh 32×32 (CIFAR10/SVHN).

- `--max-epochs`: số epoch cố định mỗi vòng; nếu bỏ qua dùng `n_epoch` của
  dataset (MNIST/FashionMNIST: 10, SVHN: 20, CIFAR10: 3). Không còn train chờ accuracy 99%.
- `--rounds 1`: train ban đầu rồi **một** lần query và train lại.
  `--rounds 0`: tiếp tục đến ngân sách `--nEnd`.
- `--nEnd`: tổng số mẫu có nhãn, gồm cả `--nStart`, mặc định theo dataset ở bảng dưới.
  Ngân sách được giới hạn bởi kích thước pool; batch cuối có thể nhỏ hơn `nQuery`.
- Mỗi vòng train lại từ cùng trọng số khởi tạo, gồm cả thống kê BatchNorm.
- `--seed` điều khiển Python, NumPy, PyTorch, chia/truncate dữ liệu và tập nhãn
  ban đầu. `--dummy` được giữ để tương thích, không thay thế seed.
- `--workers 0` mặc định chạy được trên Windows và notebook. `run.py` có main guard.

## Bốn phương pháp, ba seed

Mặc định áp dụng cho cả `run.py` và `scripts/run_experiments.py`:

| Dataset | Nhãn ban đầu (`nStart`) | Batch truy vấn (`nQuery`) | Tổng nhãn (`nEnd`) | Số lần lấy thêm nhãn |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 100 | 100 | 1000 | 9 |
| CIFAR10 | 500 | 500 | 5000 | 9 |

`--rounds 0` tính số lần query từ ngân sách, nên mặc định là 9 lần với cả hai
dataset (10 lần train nếu tính cả vòng ban đầu). Có thể ghi đè từng tham số
qua CLI. Batch truy vấn là số mẫu lấy thêm nhãn mỗi vòng.

Chạy MNIST trước, rồi CIFAR10; kiểm tra thời gian thực tế trên máy trước khi chạy dài.

```sh
python scripts/run_experiments.py --data MNIST --seeds 0 1 2 --max-epochs 10 --output results/mnist
python scripts/run_experiments.py --data CIFAR10 --seeds 0 1 2 --max-epochs 10 --device cuda --output results/cifar10
python scripts/plot_results.py results/mnist --output results/mnist.png
```

Giữ nguyên seed, truncation, dataset và cấu hình train giữa các phương pháp.
`initial_pool.npz` lưu chỉ số nhãn ban đầu và fingerprint của toàn bộ dữ liệu
train/test để đối chiếu; `selections.json` lưu chỉ số pool chọn ở từng vòng.
Không dùng truncation khác nhau để so sánh cùng một seed. Tính tái lập bitwise
được kiểm tra trên cùng môi trường; khác GPU/PyTorch có thể cho kết quả khác.
Biểu đồ hiển thị trung bình ± độ lệch chuẩn mẫu giữa các seed.

## Kết quả và resume

Mỗi thư mục kết quả có `config.json`, `metrics.csv`, `initial_pool.npz`,
`selections.json`, `checkpoint.pt`. CSV chứa round, số nhãn, accuracy, seed,
thuật toán, số epoch và thời gian acquisition/train/evaluate tính bằng giây.
Thời gian GPU được đồng bộ trước khi đo; không gồm ghi checkpoint.

```sh
python run.py --data MNIST --model mlp --alg badge --seed 0 --device cpu --trunc 500 --nStart 100 --nQuery 50 --nEnd 200 --max-epochs 2 --resume results/smoke/checkpoint.pt
```

Giữ nguyên cấu hình gốc; có thể tăng `nEnd`/`rounds`. Resume từ vòng đã hoàn tất
gần nhất, khôi phục trọng số, nhãn và RNG. Nếu bị ngắt giữa vòng thì vòng đó chạy
lại. Chỉ tải checkpoint tin cậy. Chạy mới cần thư mục khác nếu đã có checkpoint.
Runner nhiều seed cũng nhận `--resume` để tiếp tục từng thí nghiệm.

## BALD và giới hạn

BALD đã có CLI và MC dropout, ví dụ:

```sh
python run.py --data MNIST --model mlp --alg bald --dropout 0.5 --n-drop 10 --seed 0 --nEnd 300 --max-epochs 2
```

MC inference chỉ bật dropout, giữ BatchNorm ở eval. Mặc định dropout bằng 0;
BALD yêu cầu bật dropout rõ ràng. Khi so sánh với BALD, dùng cùng dropout cho
các phương pháp khác. BatchBALD chưa triển khai. BAIT/k-DPP và các chiến lược
phụ được giữ lại, chưa được kiểm chứng thực nghiệm dài như pipeline chính.

`scripts/plot_results.py` đọc CSV mới; `scripts/agg_results.py` phục vụ log cũ.
CoreSet tính khoảng cách theo chunk để giảm RAM nhưng vẫn có chi phí lớn khi
pool/tập nhãn tăng. Chưa có kết quả thực nghiệm dài để kết luận phương pháp tốt hơn.

## Kiểm tra

```sh
python -m unittest discover -s tests -v
```

Các bài kiểm tra dùng dữ liệu tổng hợp nhỏ: train/query bốn phương pháp,
epoch/round/budget, batch trùng, seed chung, resume chính xác, FashionMNIST,
embedding VGG, train ResNet và MC dropout/BatchNorm.
