# Active Learning

So sánh `acquisition` (policy học online bằng REINFORCE) với các baseline độc lập
`rand`, `entropy`, `bald`, `badge`, `coreset`, `batchbald`.
Classifier và active learning phát triển từ [BADGE](https://github.com/JordanAsh/badge).
BatchBALD dùng [batchbald_redux](https://github.com/BlackHC/batchbald_redux), pin
`e56c2607ceafc312a99c32b521bdd2355e4716fe`; LICENSE, NOTICE và thay đổi local
nằm trong `third_party/batchbald/`.

## Cài môi trường

Python 3.10+, PyTorch và torchvision tương thích. Với Conda/PowerShell:

```powershell
conda create -n prjml python=3.11 -y
conda activate prjml
python -m pip install -r requirements.txt
```

`--device auto` chọn CUDA nếu có, nếu không dùng CPU. Dataset tự tải vào `data/`
hoặc `--path`. MNIST/FashionMNIST dùng MLP/linear; ResNet/VGG dùng ảnh 3 kênh
32×32 (CIFAR10/SVHN). `--workers 0` chạy được trên Windows/notebook.

## Neural acquisition policy

`acquisition_policy.py` chứa encoder, score head, sampling không replacement,
REINFORCE và EMA. `query_strategies/neural_acquisition.py` tạo feature snapshot
đã detach từ classifier; không đọc nhãn chưa mở để tạo đặc trưng.

Mỗi điểm có embedding L2-normalized, mean MC class probabilities, predictive
entropy/log(C), BALD/log(C), top-two probability margin và khoảng cách nhỏ nhất
đến labeled train embedding chia 2. Embedding 128 với 10 lớp cho 142 chiều;
dimension được tính từ model và số lớp. Embedding và MC predictions chỉ tính một
lần mỗi round, không chạy classifier lại giữa các bước chọn điểm.

State có 7 chiều: tỷ lệ tổng nhãn/train/validation trên budget, entropy phân bố
lớp train, entropy trung bình trên pool, validation CE/(1+CE), cờ đã có validation.
Encoder: Linear(D,32) → ReLU. Head: Linear(32+7+32+2,32) → ReLU → Linear(32,1).
Policy không có BatchNorm hoặc dropout. Hidden size có thể ghi đè qua CLI.
Head nhận thêm mean encoding của selected set, min normalized embedding distance
tới selected set và tỷ lệ batch đã chọn. Context mean/distance bằng 0 khi batch rỗng.

Sample tuần tự bằng `Categorical(logits=score/temperature)`, mask điểm đã chọn
bằng -inf. Không có arm ID, epsilon-greedy, warm-up, top-k hay sampler trộn.
Chỉ mở nhãn sau khi chọn xong batch, không train classifier giữa các bước chọn.

Sau khi mở validation của round, đo CE trước/sau train trên **cùng validation
tích lũy**. Reward = CE_before − CE_after, giữ cả reward âm. Test chỉ để báo cáo.
Policy loss = −(reward − baseline_before) × sum(trajectory log-probabilities).
Đúng một Adam step/round có reward, lr=0.001, clip gradient norm=1.0. Sau step,
EMA = 0.9 × baseline_before + 0.1 × reward; baseline khởi tạo 0.
Không replay trajectory, MSE reward prediction, Bellman target hoặc PPO.

Sampling dưới no_grad. Sau khi classifier train, policy recompute bằng teacher
forcing trên cùng feature snapshot và thứ tự sampling; kiểm tra log-prob khớp
trước khi backward. Policy không update giữa sampling và recompute, không tái
tính feature bằng classifier mới. Snapshot/graph không giữ qua round hoàn tất.

## Online Conditional Improvement Learning (OCIL)

`--alg ocil` thêm acquisition classifier độc lập với policy `acquisition`.
Classifier nhận probabilities, uncertainty/confidence, pseudo-gradient và norm
của embedding, khoảng cách cosine tối thiểu tới labeled set, cùng learning state.
`--ocil-prior entropy` (mặc định) dùng predictive entropy làm sampling weight;
`--ocil-prior badge` giữ lấy mẫu BADGE tuần tự theo squared gradient distance và
first-center selection.
Sau warm-up, cả hai prior được điều chỉnh theo
`a_prior * [floor + (1-floor) * Cφ]^guidance_power`, rồi trộn uniform exploration.
Mặc định `--ocil-guidance-power 1.0`; warm-up chỉ dùng prior, không dùng
classifier guidance hay exploration.

OCIL luôn ước lượng đóng góp bằng ba lần chia batch ngẫu nhiên
(`--ocil-loo-repeats 3`), virtual SGD với `--ocil-virtual-lr 0.01` trên last layer
có bias, rồi đánh giá cross-entropy trên phần held-out;
không cập nhật task classifier để tính utility. Target mặc định là `sign`; có thể
chọn `median` bằng `--ocil-target`. Các feature/target được giữ trong replay
buffer hữu hạn và acquisition classifier tiếp tục train BCE.
Log OCIL gồm utility mean/std, positive-utility fraction, pre-update AUROC,
classifier score mean/std và contribution time.

OCIL không dùng validation labels, PPO hay MC Dropout và yêu cầu
`--val-per-round 0`. Chỉ nhãn của các điểm đã query được đưa vào utility; nhãn
unlabeled pool không được đọc. Checkpoint lưu classifier, optimizer, replay buffer
và số round để resume. Checkpoint cũ dùng nhãn gradient-alignment không tương thích
với LOO và cần chạy trong thư mục output mới.

Ví dụ smoke MNIST:

```powershell
python -u run.py --data MNIST --model mlp --alg ocil --nStart 100 --nQuery 20 --nEnd 1000 --val-per-round 0 --max-epochs 2 --trunc 1000 --rounds 4 --ocil-warmup-rounds 1 --ocil-use-labeled-distance 0 --seed 0 --device auto --output results/mnist_ocil_smoke
```

Runner hỗ trợ nhiều seed và truyền `--aug 1` mặc định cho CIFAR10 để đồng nhất
augmentation với các thí nghiệm baseline hiện tại:

```powershell
python scripts/run_experiments.py --data CIFAR10 --algorithms ocil --seeds 0 1 2 --val-per-round 0 --output results/cifar10_ocil
```

Chạy OCIL trên MNIST với ba seed, batch query 20, ngân sách 1000 nhãn và pool
train giới hạn 10000 mẫu:

```powershell
python scripts/run_experiments.py --data MNIST --model mlp --algorithms ocil --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 1000 --val-per-round 0 --max-epochs 50 --trunc 10000 --output results/mnist_ocil_trunc10000
```

## Ngân sách và chia pool

MNIST acquisition mặc định `nStart=100`, `nQuery=20`, `val-per-round=2`, `nEnd=1000`.
Mỗi batch mở 18 train + 2 validation; 45 acquisition, 46 lần train, cuối cùng
**910 train + 90 validation = 1000 nhãn tổng**. Đây là batch query, không phải
minibatch huấn luyện. Validation được tích lũy và luôn tính vào ngân sách.

`PoolState` chia train/validation độc lập, cố định theo seed. Baseline dùng cùng
`--val-per-round 2`, seed, dataset/truncation để có cùng partition và initial set.
Không so trực tiếp với log baseline cũ khác validation protocol/batch size.
Runner mặc định gồm policy và sáu baseline, dùng chung cấu hình validation.

`--rounds 0` chạy đến ngân sách; `--rounds 2` chạy hai acquisition sau train ban đầu.
Batch cuối có thể nhỏ hơn nQuery, cấp nhãn train trước rồi validation. Nếu không
có validation mới, dùng validation đã mở. Nếu chưa có validation hoặc không có
điểm train để chọn, không tạo policy update giả; vẫn tiêu thụ nhãn khả dụng đến
budget, không dừng âm thầm khi còn nhãn validation có thể mở.

Classifier dùng Adam, train lại từ cùng trọng số khởi tạo trên toàn bộ labeled
train tích lũy. `--max-epochs` giới hạn epoch mỗi vòng, không chờ accuracy 99%.
Nếu bỏ qua, dùng n_epoch dataset: MNIST/FashionMNIST 10, SVHN 20, CIFAR10 3.
Dropout 0.5 phải giữ cho mọi phương pháp trong thí nghiệm so sánh.

## Chạy smoke và thực nghiệm

Smoke hai acquisition trên MNIST thật, pool 1000, 2 epoch/round:

```powershell
python -u run.py --data MNIST --model mlp --alg acquisition --nStart 100 --nQuery 20 --nEnd 1000 --val-per-round 2 --nEmb 128 --dropout 0.5 --n-drop 20 --lr 0.001 --max-epochs 2 --trunc 1000 --rounds 2 --seed 0 --device auto --output results/mnist_acquisition_smoke2
```

Lệnh mục tiêu PowerShell; backtick phải ở cuối dòng, không có khoảng trắng sau:

```powershell
python -u run.py `
  --data MNIST --model mlp --alg acquisition `
  --nStart 100 --nQuery 20 --nEnd 1000 --val-per-round 2 `
  --nEmb 128 --dropout 0.5 --n-drop 20 `
  --lr 0.001 --max-epochs 50 --trunc 10000 `
  --acq-hidden 32 --acq-lr 0.001 `
  --acq-temperature 1.0 --acq-baseline-decay 0.9 `
  --seed 0 --device auto `
  --output results/mnist_acquisition_b20_v2_seed0
```

Runner truyền cùng cấu hình cho mọi phương pháp; chỉ chạy nhiều seed sau khi smoke ổn:

```powershell
python scripts/run_experiments.py --data MNIST --model mlp --algorithms rand entropy bald badge coreset batchbald acquisition --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 1000 --val-per-round 2 --nEmb 128 --dropout 0.5 --lr 0.001 --max-epochs 50 --trunc 10000 --output results/mnist_comparable_acquisition
```

`--trunc` mặc định là 10000; truyền `--trunc -1` để không giới hạn pool train.
CLI chung vẫn cho dataset/budget khác. Mặc định run.py cho baseline MNIST không
truyền tham số là 100/100/1000, không validation; CIFAR10 là 500/500/5000.
Vì vậy dùng runner hoặc truyền đầy đủ protocol trên khi so với acquisition.

## MC dropout, RNG và resume

`models.py` chứa MLP/linear với `(logits, embedding)` và `get_embedding_dim()`.
Dropout training độc lập giữa input, evaluation tắt; MC giữ một feature mask cố
định trên toàn pool ở mỗi posterior sample. Context manager giữ BatchNorm ở eval,
khôi phục training flags và xóa mask cache trong finally.
`predict_mc_log_probs` trả `[N,K,C]` log_softmax float64; API cũ có wrapper `[K,N,C]`.
BALD và BatchBALD dùng chung predictions. BatchBALD giữ greedy joint information,
chuyển exact → sampled theo threshold upstream; không thay bằng top-k BALD.
`n-drop >= 2`, `joint-samples >= n-drop` và chia hết cho n-drop (mặc định 20/1000).
Entropy bảo vệ 0 log 0 và báo lỗi NaN/Inf thay vì fallback random.

Cả feature extraction, sampling và update policy đều cách ly RNG classifier bằng
`acquisition_rng`. Seed điều khiển Python/NumPy/PyTorch/CUDA; `--dummy` không thay seed.
Tái lập được kiểm tra trong cùng môi trường; phần cứng/version khác có thể cho
sai số số học khác.

Output có config.json, metrics.csv, initial_pool.npz, selections.json,
checkpoint.pt và acquisition_history.json cho acquisition/OCIL. Neural acquisition
lưu reward, baseline, trajectory và update metrics; OCIL lưu selected indices,
utility/positive fraction và classifier update. Không ghi tensor feature pool vào
JSON. CSV giữ accuracy, train/acquisition/evaluation timing,
labels_train/labels_val/labels_total.

Checkpoint chỉ ở round hoàn tất: classifier, pool, RNG, acquisition network,
optimizer, EMA, version/config và history. Dùng lại tham số gốc rồi thêm
`--resume path/checkpoint.pt`; có thể tăng nEnd/rounds. Ngắt giữa round thì chạy
lại round đó. Chỉ load checkpoint tin cậy. Checkpoint bandit cũ bị từ chối rõ ràng,
không có flag chuyển về implementation cũ. Dùng output mới, không ghi đè log cũ.

```powershell
python scripts/plot_results.py results/mnist_comparable_acquisition --budget-axis labels_total --output results/mnist_comparable_acquisition.png
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

Kiểm tra feature/privacy, selection không trùng/không lẫn validation hoặc nhãn đã
mở, sample/recompute log-prob, reward âm, EMA trước/sau, đúng một optimizer step,
không replay, classifier gradient isolation, RNG isolation và resume. Baseline
vẫn có tests train/query, VGG/ResNet, FashionMNIST, exact BatchBALD vs enumeration,
MC mask invariance và batch 20 hữu hạn.
