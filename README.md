# Thực nghiệm Active Learning

So sánh Random (`rand`), Entropy (`entropy`), CoreSet (`coreset`), BADGE
(`badge`), BALD (`bald`) và BatchBALD (`batchbald`) trên cùng dữ liệu,
model, cấu hình train, dropout và tập nhãn ban đầu theo seed.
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

## Sáu phương pháp, ba seed

Mặc định chung của `run.py` (có thể ghi đè từng tham số):

| Dataset | Nhãn ban đầu (`nStart`) | Batch truy vấn (`nQuery`) | Tổng nhãn (`nEnd`) | Số lần lấy thêm nhãn |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 100 | 100 | 1000 | 9 |
| CIFAR10 | 500 | 500 | 5000 | 9 |

`--rounds 0` tính số lần query từ ngân sách, nên mặc định là 9 lần với cả hai
dataset (10 lần train nếu tính cả vòng ban đầu). Có thể ghi đè từng tham số
qua CLI. Batch truy vấn là số mẫu lấy thêm nhãn mỗi vòng.

## Contextual bandit với validation tuần tự

`--alg bandit` dùng một mạng hồi quy reward tức thời để chọn giữa bốn batch
ứng viên Random, BALD, BADGE và CoreSet. Mỗi proposer dùng chung classifier
hiện tại; acquisition không huấn luyện thử classifier riêng. Bandit warm-up
5 round theo round-robin, sau đó chọn bằng epsilon-greedy (mặc định
`epsilon=0.2`) và cập nhật MSE trên replay buffer tối đa 256 transition.
Reward là `val_ce_before - val_ce_after`; reward âm được giữ nguyên. Test chỉ
dùng để báo cáo accuracy.

Khi `--val-per-round` khác 0, sau truncation pool train được chia ngẫu nhiên
thành 80% ứng viên train và 20% ứng viên validation bằng RNG riêng theo seed.
Pool validation không được query hay đưa vào training; mỗi round chỉ mở tiếp
các nhãn validation theo thứ tự cố định sau khi đã chọn batch train.
`--nQuery` và `--nEnd` tính tổng nhãn train + validation. `nQuery=100` với
`val-per-round=10` mở 90 nhãn train và 10 nhãn validation mỗi round. Với
`nStart=100`, `nEnd=5000`, sẽ có 49 acquisition round (50 mốc tính cả round 0),
4.510 nhãn train và 490 nhãn validation. Tổng ngân sách 5.000 nhãn bằng
baseline có `nEnd=5000`.

Chạy smoke test hai round trước:

```powershell
python -u run.py --data MNIST --model mlp --alg bandit --nStart 100 --nQuery 100 --val-per-round 20 --nEnd 300 --rounds 2 --trunc 1000 --nEmb 128 --dropout 0.5 --n-drop 20 --lr 0.001 --max-epochs 2 --seed 0 --device auto --output results/mnist_bandit_smoke
```

Lệnh mục tiêu với tổng ngân sách 5.000 nhãn:

```powershell
python -u run.py `
  --data MNIST --model mlp --alg bandit `
  --nStart 100 --nQuery 100 --val-per-round 10 `
  --nEnd 5000 --rounds 49 `
  --trunc 10000 --nEmb 128 `
  --dropout 0.5 --n-drop 20 `
  --lr 0.001 --max-epochs 50 `
  --bandit-hidden 32 --bandit-lr 0.001 `
  --bandit-epsilon 0.2 --bandit-warmup 5 `
  --bandit-updates 10 `
  --seed 0 --device auto `
  --output results/mnist_bandit_90train10val_seed0
```

`checkpoint.pt` lưu classifier, partition/reveal state, bandit, optimizer,
replay buffer và RNG tại round hoàn tất. `bandit_history.json` lưu score,
feature và batch ứng viên của từng arm. Baseline cũng hỗ trợ
`--val-per-round 20` nhưng không cập nhật bandit. Vẽ accuracy theo số nhãn
train hoặc tổng số nhãn đã mở:

```powershell
python scripts/plot_results.py results/mnist_bandit_90train10val_seed0 --budget-axis labels_train
python scripts/plot_results.py results/mnist_bandit_90train10val_seed0 --budget-axis labels_total --output results/mnist_bandit_total.png
```

Runner `scripts/run_experiments.py` mặc định thí nghiệm MNIST mới: MLP embedding
128, 100 nhãn ban đầu, batch acquisition **20**, ngân sách **1000** nhãn,
Adam lr **0.001**, **50** epoch/round và dropout **0.5 cho cả sáu phương pháp**.
Đó là **45 lần acquisition, 46 lần train**, gồm vòng train ban đầu.
Hai tham số riêng: `n_drop=20` posterior samples và `joint_samples=1000`
joint entropy samples; chúng không phải acquisition batch size.
Runner vẫn dùng 500/500/5000 cho CIFAR10 và tự chọn ResNet nếu không chỉ định model.

```sh
python scripts/run_experiments.py --data MNIST --model mlp --algorithms rand entropy coreset badge bald batchbald --seeds 0 1 2 --nStart 100 --nQuery 20 --nEnd 1000 --nEmb 128 --lr 0.001 --max-epochs 50 --dropout 0.5 --n-drop 20 --joint-samples 1000 --output results/mnist_b20
python scripts/plot_results.py results/mnist_b20 --output results/mnist_b20.png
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
Các tham số `n_drop`, `joint_samples`, dropout và giao thức RNG mới được lưu
trong config/checkpoint và kiểm tra khi resume. Checkpoint tạo trước khi tích hợp
BatchBALD không tương thích giao thức RNG mới; dùng thư mục mới để chạy lại.

## BatchBALD và MC dropout

Lõi BatchBALD được vendored từ [BlackHC/batchbald_redux](https://github.com/BlackHC/batchbald_redux)
tại commit `e56c2607ceafc312a99c32b521bdd2355e4716fe`. LICENSE, NOTICE, nguồn
và các thay đổi nằm trong `batchbald/`. Lõi giữ exact joint entropy
khi `C ** số_biến_đã_chọn <= joint_samples`, rồi chuyển sang sampled joint entropy.
BatchBALD tối đa hóa joint mutual information theo greedy, không dùng top-k BALD.

Lệnh chạy đầy đủ dưới đây là **một dòng**, dùng được trong PowerShell:

```powershell
python run.py --data MNIST --model mlp --alg batchbald --nStart 100 --nQuery 20 --nEnd 1000 --nEmb 128 --dropout 0.5 --n-drop 20 --joint-samples 1000 --lr 0.001 --max-epochs 50 --seed 0 --device auto --output results/mnist_batchbald_b20_budget1000_seed0
```

Để chạy smoke một lần acquisition trên MNIST thật, thêm `--rounds 1 --trunc 1000`
và dùng một thư mục output khác. Không tự chạy cả ba seed trước khi kiểm tra smoke.

MLP/linear nằm trong `models.py`, trả `(logits, embedding)` và hỗ trợ
`get_embedding_dim()`. `ConsistentDropout` dùng mask độc lập giữa các input khi
train, tắt khi test và giữ một mask feature cho toàn bộ pool ở mỗi MC posterior
sample. `mc_dropout` giữ BatchNorm ở eval và khôi phục mọi cờ training, xóa mask
cache cả khi có exception.

BALD và BatchBALD dùng chung `Strategy.predict_mc_log_probs(indices, n_mc)` với
shape `[N,K,C]`, log_softmax float64, dummy labels và transform deterministic.
Wrapper dropout cũ vẫn trả `[K,N,C]`. Đổi minibatch size không đổi posterior
sample, ngoài sai số số học. RNG acquisition được tách theo seed/round và khôi
phục RNG train bằng try/finally; tăng số MC samples không làm đổi RNG vòng train sau.

`n_drop >= 2`, `joint_samples >= n_drop`, và `joint_samples` phải chia hết cho
`n_drop`. Entropy dùng float64, bảo vệ `0 log 0`, báo lỗi NaN/Inf thay vì chuyển
sang random. `--dropout` mặc định riêng của `run.py` vẫn bằng 0, nên phải bật
dropout rõ ràng cho BALD/BatchBALD và giữ cùng giá trị ở mọi baseline.

BAIT/k-DPP và các chiến lược phụ được giữ lại, chưa được kiểm chứng thực nghiệm dài.

`scripts/plot_results.py` đọc CSV mới; `scripts/agg_results.py` phục vụ log cũ.
CoreSet tính khoảng cách theo chunk để giảm RAM nhưng vẫn có chi phí lớn khi
pool/tập nhãn tăng. Chưa có kết quả thực nghiệm dài để kết luận phương pháp tốt hơn.

## Kiểm tra

```sh
python -m unittest discover -s tests -v
```

Các bài kiểm tra dùng dữ liệu tổng hợp nhỏ: train/query sáu phương pháp,
epoch/round/budget, batch trùng, seed chung, resume chính xác, FashionMNIST,
embedding VGG, train ResNet và MC dropout/BatchNorm. BatchBALD batch 1 được đối
chiếu BALD; greedy exact được so với liệt kê trực tiếp mọi nhãn; kiểm tra chuyển
exact → sampled, batch 20 hữu hạn, xác suất 0, minibatch invariance, khôi phục
context khi lỗi, RNG isolation và resume khớp selections/trọng số với chạy liền.
Bandit kiểm tra phân vùng/reveal pool, tách validation khỏi train/query, action
không phụ thuộc nhãn chưa mở hoặc nhãn test, reward âm, warm-up, replay/update
và resume khớp chạy liền.
