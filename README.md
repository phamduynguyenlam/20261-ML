# Data-Efficient Counterfactual Acquisition Learning (DECAL)
**Bài tập lớn Nhập môn Học máy và Khai phá dữ liệu – IT3190**

## Thành viên nhóm

| Họ và tên | MSSV |
|---|---|
| Phạm Duy Nguyên Lâm | 202400055 |
| Đinh Thái Sơn | 202416746 |
| Nguyễn Quý Trung | 202416756 |

## Giới thiệu thuật toán
DECAL là thuật toán học chủ động theo lô (batch active learning), kết hợp predictive entropy với một mạng phụ được học online để lựa chọn các mẫu có khả năng cải thiện mô hình. Với batch mới $A$ và tập train đã gán nhãn trước round đó $R$, utility của từng mẫu $i \in A$ là $u_i = CE_R(W'_{A\setminus\{i\}}) - CE_R(W'_A)$. Mỗi $W'$ là một bước SGD ảo trên tầng tuyến tính cuối, lần lượt dùng toàn bộ batch hoặc toàn bộ batch bỏ mẫu $i$; đánh giá trên toàn bộ $R$, không chia batch mới thành hai nửa ngẫu nhiên. Mặc định, utility dương được gán nhãn 1, utility còn lại gán nhãn 0 và mạng phụ được huấn luyện bằng binary cross-entropy. Có thể chọn `--ocil-objective regression` để hồi quy utility đã chuẩn hóa theo batch bằng Huber loss; cách tính utility và mạng task classifier không đổi.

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

### Theo dõi độ đa dạng của batch

### Chọn mẫu đại diện bằng MMD

`--alg herding` chọn tuần tự ảnh làm giảm MMD của **tập nhãn tích lũy** so với toàn training pool. Representation cố định trong run là vector pixel MNIST chuẩn hóa về [0,1], đưa qua 256 random Fourier features của Gaussian kernel (`--mmd-dim 256 --mmd-bandwidth 7`). Cùng seed và hai tham số này tạo cùng không gian feature cho mọi phương pháp; `--mmd-eval` ghi `mmd_squared` trong `metrics.csv` của Random/Entropy để so tại mỗi ngân sách. Thí nghiệm này kiểm tra mục tiêu fit phân phối ảnh, chưa kết hợp acquisition classifier. Dùng cùng `--trunc`, seed và ngân sách cho các run.

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms rand entropy herding --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 1000 --trunc 10000 --nEmb 128 --lr 0.001 --dropout 0.5 --max-epochs 50 --mmd-eval --device auto --output results/mnist_mmd_comparison
```

Khi các run kết thúc ở ngân sách khác nhau, dùng `plot.py --budget 500` để vẽ tới cùng mốc 500 nhãn. Ví dụ: `python plot.py --decal results/mnist_decal_sequential_seed0 results/mnist_decal_sequential --baselines results/overnight --budget 500 --output results/compare_budget500.pdf --no-show`. Tham số `--budget` chỉ cắt biểu đồ ở mốc đã có trong mọi run; nếu một run chưa tới mốc yêu cầu, script báo lỗi.

Mỗi round sau khi chọn mẫu, `metrics.csv` ghi `batch_nn_distance_mean`, `batch_nn_distance_median` và `batch_nn_distance_min` cho DECAL, Random, Entropy và các baseline khác. Mỗi giá trị là khoảng cách Euclid tới ảnh gần nhất **trong cùng batch** trên embedding L2-normalized của classifier trước khi train round mới. Round 0 hoặc batch chỉ có một ảnh ghi giá trị trống. So sánh các cột này ở cùng round, seed, model và ngân sách; giá trị nhỏ cho thấy batch có các embedding gần nhau, chưa tự chứng minh ảnh trùng nội dung hay accuracy kém. Các giá trị cũng có trong `acquisition_history.json` của DECAL.

### Neural acquisition với PPO

`--alg acquisition` chọn tuần tự 18 nhãn train và 2 nhãn validation khi dùng `--nQuery 20 --val-per-round 2`. Policy được cập nhật bằng PPO-Clip theo từng bước chọn, tối đa 5 epoch trên cùng trajectory; reward là mức giảm cross-entropy trên tập validation tích lũy. Cấu hình mặc định là `--acq-lr 0.0003 --acq-ppo-epochs 5 --acq-clip-eps 0.1 --acq-target-kl 0.01`. `metrics.csv` và `acquisition_history.json` ghi loss, ratio, clip fraction, KL có điều kiện, entropy chuẩn hóa, gradient norm và số epoch PPO thực chạy. Checkpoint PPO có version riêng; checkpoint acquisition REINFORCE cũ cần chạy lại từ đầu.

### DECAL theo thứ tự chọn trong batch

`--ocil-virtual-steps 5` (hoặc `10`) tạo utility bằng nhiều bước SGD ảo trên head cho từng prefix, tính lại gradient sau mỗi bước. Mỗi bước giữ learning rate `--ocil-virtual-lr` và chia tổng gradient cho batch size; mặc định 1 bước. Tham số này áp dụng cho `sequential-prefix`, được lưu vào config để kiểm tra khi resume. Nó khác `--ocil-epochs`, là số epoch train acquisition classifier trên replay.

Biến thể `--ocil-observe-per-query` chỉ dùng với `--ocil-utility sequential-prefix --ocil-reference archive`. Đây là giao thức oracle phản hồi từng ảnh: chọn ảnh, nhận nhãn thật, cập nhật gradient của prefix bằng nhãn vừa nhận, rồi chọn ảnh tiếp theo. Các ứng viên chưa query vẫn dùng gradient theo nhãn giả. Task model và acquisition classifier giữ nguyên trọng số trong round; cuối round mới tính utility và train như thường. Feature trong replay được lưu đúng lúc chọn. Mỗi ảnh nhận nhãn một lần và chiếm một đơn vị ngân sách. Biến thể có checkpoint/replay riêng, không resume từ bản batch query song song. So sánh accuracy với baseline batch song song cần ghi rõ khác biệt về thời điểm oracle phản hồi.

Lệnh PowerShell thử một seed:

```
python run.py --data MNIST --model mlp --alg decal --nStart 100 --nQuery 20 --nEnd 1000 --trunc 10000 --nEmb 128 --lr 0.001 --dropout 0.5 --max-epochs 50 --ocil-utility sequential-prefix --ocil-batch-context gradient-summary --ocil-reference archive --ocil-observe-per-query --ocil-prior entropy --ocil-target sign --seed 0 --device auto --output results/mnist_decal_per_query_seed0
```

Thêm `--ocil-reference future --ocil-future-rounds 3` để tính target sau khi nhận ba batch tiếp theo, dùng embedding và xác suất được lưu tại round gốc. `acquisition_history.json` ghi `completed_targets` với round gốc, round tạo target, kích thước reference, AUROC tính từ score đã lưu và target. Các batch cuối chưa đủ ba round nằm trong checkpoint và chỉ được xử lý khi chạy tiếp. Feature prefix vẫn dùng pseudo-gradient; utility dùng nhãn thật sau query. Hai tham số được lưu trong config và kiểm tra khi resume.

Chế độ `--ocil-reference historical-cross --ocil-history-states 3` dùng batch mới để tạo target dưới tối đa ba snapshot cũ, từ round `r-2` trở về trước. Reference gồm các batch đã gán nhãn sau snapshot nhưng trước query hiện tại. Mỗi snapshot lưu feature, embedding, xác suất và acquisition classifier của thời điểm đó; nhãn của batch mới chỉ được dùng sau query. Mạng acquisition update một lần sau khi thêm target của tất cả snapshot. `acquisition_history.json` ghi từng `state_round`, `query_round`, `reference_size`, tỷ lệ target dương, utility, AUROC và thời gian tạo target.

Chế độ `--ocil-utility sequential-prefix --ocil-batch-context gradient-summary` giữ feature tĩnh từ classifier task ở đầu round, rồi thêm bốn feature theo prefix đã chọn: phần batch đã chọn, cờ có ảnh đã chọn, khoảng cách tới gradient BADGE giả gần nhất và cosine trung bình. Mạng acquisition được chấm lại trước từng lựa chọn mà không cập nhật trọng số. Nhãn thật của batch chỉ được dùng sau query để tính utility theo giảm cross-entropy trên tập train cũ với virtual update cộng dồn, mẫu số cố định bằng kích thước batch. `acquisition_history.json` lưu utility mode, thời gian chấm điểm và AUROC trước update theo từng vị trí (giá trị `null` khi chưa đủ hai lớp target). `full-batch-loo` vẫn là chế độ mặc định và có checkpoint riêng.

Lệnh PowerShell chạy một seed với MNIST, 100 nhãn đầu, batch 20 và tổng ngân sách 1.000 nhãn:

```
python run.py --data MNIST --model mlp --alg decal --nStart 100 --nQuery 20 --nEnd 1000 --nEmb 128 --trunc 10000 --lr 0.001 --dropout 0.5 --max-epochs 50 --seed 0 --device auto --val-per-round 0 --ocil-utility sequential-prefix --ocil-batch-context gradient-summary --ocil-prior entropy --ocil-target sign --output results/mnist_decal_sequential_seed0
```

## 2. Chạy thực nghiệm
Tên thuật toán trong mã nguồn và CLI là `decal`; các tham số cấu hình hiện giữ tiền tố `--ocil-` để tương thích.

### MNIST
Chạy DECAL với MLP, 100 nhãn ban đầu, 20 nhãn mỗi vòng, ngân sách 500 nhãn và pool 10.000 mẫu:

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-prior entropy --ocil-target sign --ocil-virtual-lr 0.01 --device auto --output results/decal_mnist_full_batch_loo
```

### DECAL prior Uniform

Trong 3 warm-up rounds, lấy mẫu uniform không hoàn lại trên toàn bộ unlabeled pool. Sau warm-up, classifier/regressor chấm điểm toàn bộ pool; điểm được sigmoid rồi dùng làm guidance trên prior uniform, cùng `--ocil-floor`, `--ocil-guidance-power` và `--ocil-exploration`. Không có lọc entropy Top-K. Prior này cần acquisition learner nên không áp dụng cho `decal-no-classifier`.

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective classification --ocil-warmup-rounds 3 --ocil-prior uniform --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-target sign --ocil-virtual-lr 0.01 --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-guidance-power 1 --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_uniform_classification
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective regression --ocil-warmup-rounds 3 --ocil-prior uniform --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-target sign --ocil-virtual-lr 0.01 --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-guidance-power 1 --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_uniform_regression
```

### DECAL với entropy top-k

Trong 3 warm-up rounds, DECAL lấy mẫu stochastic theo entropy trên toàn bộ unlabeled pool. Sau warm-up, `--ocil-prior entropy-topk` lấy Top-K theo entropy, chọn `floor((1 - exploration) * batch_size)` điểm có classifier score cao nhất trong Top-K, rồi lấy phần còn lại theo entropy trên toàn bộ pool chưa chọn. Với batch 20 và exploration 0.1, mỗi vòng chọn 18 điểm theo classifier và 2 điểm entropy. Nhánh này không áp dụng probability floor hoặc guidance power.

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 100 --ocil-exploration 0.1 --ocil-target sign --ocil-virtual-lr 0.01 --device auto --output results/mnist_decal_entropy_top100_two_stage
```

### Entropy Top-100 w/o Classifier

Variant này dùng cùng warm-up, candidate Top-K và entropy exploration; thay 18 điểm exploitation bằng uniform random sampling không hoàn lại trong Top-K. Không khởi tạo classifier acquisition hay tính utility.

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal-no-classifier --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 100 --ocil-exploration 0.1 --ocil-guidance-power 0 --device auto --output results/mnist_decal_entropy_top100_no_classifier
```

### Entropy Top-500

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 500 --ocil-exploration 0.1 --ocil-target sign --ocil-virtual-lr 0.01 --device auto --output results/mnist_decal_entropy_top500_two_stage
```

### So sánh classification và regression

`classification` là mặc định và giữ nguyên BCE/sigmoid cùng target `sign` hoặc `median`. Với `regression`, mỗi queried batch được chuẩn hóa bằng `(utility - mean) / (std + 1e-8)` rồi học bằng Huber loss (`delta=1`). Regression lưu cả utility thô và target chuẩn hóa trong replay; batch có utility standard deviation nhỏ hơn `1e-8` không được đưa vào replay và không cập nhật mạng. Với entropy, BADGE và uniform, sigmoid của output regression được dùng làm guidance; với entropy-topk, candidate được xếp hạng trực tiếp bằng output regression.

Các lệnh sau chạy đủ ba seed, cùng cấu hình MNIST (100 nhãn ban đầu, batch 20, budget 500, pool 10.000, tối đa 50 epoch). Mỗi objective/prior có output directory riêng:

**Stochastic entropy**

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective classification --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy --ocil-guidance-power 1 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_entropy_classification
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective regression --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy --ocil-guidance-power 1 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_entropy_regression
```

**BADGE**

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective classification --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior badge --ocil-guidance-power 1 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_badge_classification
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective regression --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior badge --ocil-guidance-power 1 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_badge_regression
```

**Entropy Top-100**

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective classification --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 100 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_entropy_top100_classification
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective regression --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 100 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_entropy_top100_regression
```

**Entropy Top-500**

```
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective classification --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 500 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_entropy_top500_classification
python scripts/run_experiments.py --data MNIST --model mlp --algorithms decal --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 500 --trunc 10000 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective regression --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy-topk --ocil-top-k 500 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/mnist_decal_entropy_top500_regression
```

**CIFAR-10, stochastic entropy**

```
python scripts/run_experiments.py --data CIFAR10 --model resnet --algorithms decal --seeds 0 1 2 --nStart 200 --nQuery 50 --nEnd 1000 --trunc 10000 --aug 1 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective classification --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy --ocil-guidance-power 1 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/cifar10_decal_entropy_classification
python scripts/run_experiments.py --data CIFAR10 --model resnet --algorithms decal --seeds 0 1 2 --nStart 200 --nQuery 50 --nEnd 1000 --trunc 10000 --aug 1 --max-epochs 50 --lr 0.001 --dropout 0.5 --val-per-round 0 --ocil-objective regression --ocil-hidden 32 --ocil-lr 0.001 --ocil-epochs 10 --ocil-replay-size 2048 --ocil-minibatch 64 --ocil-warmup-rounds 3 --ocil-prior entropy --ocil-guidance-power 1 --ocil-virtual-lr 0.01 --ocil-target sign --ocil-floor 0.2 --ocil-exploration 0.1 --ocil-selection badge --ocil-use-labeled-distance 1 --device auto --output results/cifar10_decal_entropy_regression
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
- `acquisition_history.json`: thống kê candidate pool, số mẫu exploitation/exploration, entropy, classifier scores và utility. Với regression, file có các metric pre-update Spearman/Pearson/AUROC, MAE/MSE trên target chuẩn hóa, thống kê utility/output/guidance và training loss; correlation hoặc AUROC không xác định được ghi là `null`. Các trường classifier/utility để trống trong ablation w/o Classifier.
- `config.json`: cấu hình thực nghiệm, bao gồm objective để tách nhóm classification và regression khi vẽ biểu đồ.
- `checkpoint.pt`: trạng thái mô hình, replay buffer và optimizer để tiếp tục thực nghiệm; resume từ checkpoint có objective khác sẽ bị từ chối.

### Vẽ DECAL cùng các baseline

Truyền output root của đúng một nhóm DECAL và một hoặc nhiều root baseline. Các run DECAL/OCIL nằm bên trong baseline roots sẽ tự động bị bỏ qua.

```
python plot.py --decal results/mnist_decal_entropy_stochastic --baselines results/overnight --output results/mnist_decal_entropy_stochastic_vs_baselines.pdf --no-show
```
