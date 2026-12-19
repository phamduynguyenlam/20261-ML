# Pilot: reweight entropy prior bằng utility trên validation

## Ý tưởng và nguồn gốc

DECAL gốc trong repo học một mạng phụ dự đoán utility rồi nhân guidance vào entropy prior. Pilot này giữ khung đó, nhưng định nghĩa utility của điểm đã query là mức giảm cross-entropy trên **tập validation có nhãn, tách khỏi train** sau một bước SGD ảo trên linear head. Mỗi điểm dùng cùng hệ số `virtual_lr / batch_size`, cùng mô hình và cùng validation set. Vì thế target không đổi theo mẫu số `B`/`B-1` như full-batch LOO của DECAL gốc. Mạng phụ hồi quy utility được chuẩn hóa trong từng queried batch bằng Huber loss, dùng lại kiến trúc và feature của repo.

Gọi `p0(x)` là predictive entropy được chuẩn hóa trên unlabeled pool và `s(x)` là dự đoán của mạng phụ. Sau warm-up, chọn không hoàn lại theo

\[
q_\lambda(x)=\frac{p_0(x)\exp(\lambda s(x))}{\sum_z p_0(z)\exp(\lambda s(z))},\qquad
q(x)=0.9q_\lambda(x)+0.1p_0(x).
\]

`λ` được tìm bằng chia đôi để `KL(qλ || p0) ≤ 0.05` (giá trị mặc định); sau pha trộn, KL thực tế có thể nhỏ hơn. Trừ trung bình của `s` dưới `p0` và chia độ lệch chuẩn trong mã chỉ thay thang của `λ`, không thay phân phối tối ưu. Do đó `c(x)=exp(λs(x))` luôn dương, có tác dụng được đo bằng KL/total variation của `q` so với `p0`. `--adv-target-kl 0` là ablation chính xác: vẫn huấn luyện mạng phụ nhưng chọn theo `p0`.

Công thức `qλ` giải bài toán `max_q E_q[s(x)]` với `KL(q || p0) ≤ δ` khi ràng buộc hoạt động: Lagrangian cho `log(q(x)/p0(x)) = λs(x) + constant`. Đây là diễn giải lý thuyết cho việc giữ `c` có tác dụng nhưng không để scorer đẩy policy quá xa prior. Nếu scorer sai nhiều, diễn giải này không bảo đảm tăng accuracy. Chẳng hạn với scorer đã hiệu chuẩn sao cho `|s(x)-u(x)| ≤ ε` trên mọi ứng viên, nghiệm tối ưu cho `s` trong tập KL khả thi có expected *true* utility kém nghiệm tối ưu cho `u` nhiều nhất `2ε`; điều kiện hiệu chuẩn đó **chưa được kiểm chứng** ở pilot này. Pha trộn 10% với `p0` cũng khiến policy cuối không còn là nghiệm chính xác của bài toán ràng buộc trên.

Đây là **tổ hợp ở cấp dự án**, chưa có bằng chứng là thuật toán mới trong toàn bộ literature. Thành phần học dự đoán lợi ích query có tiền lệ ở [Learning Active Learning](https://proceedings.neurips.cc/paper/2017/hash/8ca8da41fe1ebc8d3ca31dc14f5fc56c-Abstract.html); mục tiêu validation sau cập nhật mô hình có quan hệ với [GLISTER](https://arxiv.org/abs/2012.10630); việc lấy mẫu stochastic theo acquisition score có tiền lệ ở [Stochastic Batch Acquisition](https://mlanthology.org/tmlr/2023/kirsch2023tmlr-stochastic/). Dạng mũ theo prior và ràng buộc KL xuất phát từ nguyên lý Gibbs/variational cổ điển, xem [Theorem 6.3 trong Acta Numerica](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/AFE1143DC57B9D2B33774997A620E277/S0962492923000016a.pdf/overcoming_the_timescale_barrier_in_molecular_dynamics_transfer_operators_variational_principles_and_machine_learning.pdf#page=106). Mối liên hệ với các nguồn này là cơ sở thiết kế, không phải tuyên bố họ dùng đúng công thức của pilot. Các đánh giá active learning với ít seed có thể thiên lệch; xem [On Statistical Bias in Active Learning](https://openreview.net/forum?id=JiYq3eqTKY).

## Thiết kế thí nghiệm

Tất cả chạy CPU bằng task model có sẵn trong repo: MLP cho MNIST, ResNet18 cho CIFAR-10; `lr=0.001`, `dropout=0.5`, không augmentation, cùng pool split, nhãn ban đầu và seed giữa các thuật toán. Nhãn validation **được tính vào tổng ngân sách** và không được đưa vào train task model. Test set chỉ dùng báo accuracy sau mỗi vòng. Để đối chứng, dùng (1) `entropy` chọn top entropy xác định, (2) DECAL gốc `full-batch-loo` với classification target và entropy prior, (3) `decal-advantage` với KL=0. So sánh (3) với pilot KL=.05 cô lập tác dụng của `c` trong cùng một quy trình huấn luyện mạng phụ. So sánh với DECAL gốc còn thay cả utility và objective nên không cô lập từng thành phần.

MNIST: pool truncation 2.000, 100 train + 50 validation ban đầu, batch 20, tổng 230 nhãn, 4 vòng query, tối đa 10 epoch mỗi vòng, seed 0/1/2. CIFAR-10: pool truncation 5.000, 500 train + 100 validation ban đầu, batch 100, tổng 800 nhãn, 2 vòng query, tối đa 20 epoch, seed 0. Với CIFAR-10, nhánh KL=0 được fork từ checkpoint của nhánh KL=.05 sau vòng warm-up thứ nhất: cùng model, tập đã chọn, mạng phụ và trạng thái RNG tại quyết định cần kiểm tra; chỉ thay KL cap. `entropy` bắt đầu từ cùng checkpoint round 0 của riêng nó rồi resume để hoàn thành hai vòng.

### Accuracy cuối

| Dataset | Phương pháp | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---:|---:|---:|---:|
| MNIST | Entropy top | 78.84% | 78.18% | 74.71% | 77.24% |
| MNIST | DECAL gốc | 77.47% | 77.66% | 75.07% | 76.73% |
| MNIST | Pilot, KL=0 | 77.28% | 77.97% | 75.63% | 76.96% |
| MNIST | Pilot, KL=.05 | 77.80% | 79.11% | 76.20% | 77.70% |
| CIFAR-10 | Entropy top | 29.60% | — | — | — |
| CIFAR-10 | Pilot, KL=0 | 31.46% | — | — | — |
| CIFAR-10 | Pilot, KL=.05 | 32.37% | — | — | — |

Trên MNIST, pilot KL=.05 hơn cùng thuật toán KL=0 trung bình **0,74 điểm phần trăm**, dương ở cả ba seed; hơn DECAL gốc 0,97 điểm và entropy top 0,46 điểm trung bình. Trên CIFAR-10, pilot hơn KL=0 0,91 điểm và entropy top 2,77 điểm tại seed duy nhất. Ở các vòng đã có guidance trên MNIST, KL thực tế trung bình 0,0403 và total variation trung bình 0,1125: `c` thực sự đổi phân phối query. Tuy nhiên Spearman giữa score dự đoán trước update và utility thực quan sát trên điểm được chọn trung bình **-0,059** trong chín vòng có guidance; hiện chưa có bằng chứng mạng phụ dự đoán đúng utility. Số seed nhỏ, số nhãn/epoch thấp và CIFAR-10 chỉ một seed khiến các mức tăng accuracy chỉ là tín hiệu thăm dò, chưa chứng minh cải thiện ổn định hoặc ý nghĩa thống kê. Spearman trên mẫu được chọn cũng chịu selection bias.

Raw outputs nằm trong `results/adv_pilot_mnist_{entropy,decal,kl0,advantage}_seed{0,1,2}/` và `results/adv_pilot_cifar10_{bootstrap,kl0_fork,advantage20}_seed0/`: mỗi thư mục có `config.json`, `metrics.csv`, checkpoint và selections. `bootstrap` là baseline entropy của CIFAR-10. Một CIFAR-10 smoke test 6 epoch ban đầu học gần mức ngẫu nhiên và **không** được dùng trong bảng. Tất cả độ chênh được tính từ accuracy cuối, chưa phải area-under-learning-curve.

## Chạy lại

Ví dụ MNIST, đổi `--alg`/`--adv-target-kl`/`--output` theo từng hàng trong bảng và `--seed` thành 0, 1, 2:

```powershell
python run.py --data MNIST --model mlp --alg decal-advantage --nStart 100 --initial-val 50 --nQuery 20 --nEnd 230 --rounds 4 --trunc 2000 --max-epochs 10 --lr 0.001 --dropout 0.5 --ocil-warmup-rounds 1 --adv-target-kl 0.05 --seed 0 --device cpu --output results/adv_pilot_mnist_advantage_seed0
```

CIFAR-10:

```powershell
python run.py --data CIFAR10 --model resnet --alg decal-advantage --nStart 500 --initial-val 100 --nQuery 100 --nEnd 800 --rounds 2 --trunc 5000 --max-epochs 20 --lr 0.001 --dropout 0.5 --aug 0 --ocil-warmup-rounds 1 --adv-target-kl 0.05 --seed 0 --device cpu --output results/adv_pilot_cifar10_advantage20_seed0
```

Kiểm tra toán học cho bước ảo và ràng buộc KL cùng regression/DECAL cũ: `python -m unittest tests.test_prior_advantage tests.test_conditional_improvement tests.test_decal_no_classifier` (25 tests pass). `tests.test_pool_state` và hai bài test pipeline về budget/validation separation, DECAL resume cũng pass (4 tests).

## Bước tiếp theo để đánh giá nghiêm túc

Giữ nguyên cấu hình đã chọn trước khi xem test, chạy ít nhất 5–10 seed trên ngân sách nhãn lớn hơn và báo cả đường learning curve với khoảng tin cậy paired. Thêm ablation tách *validation utility*, *regression objective* và *KL policy*; hiện bảng chỉ cô lập KL policy. Đo ranking trên một tập query ngẫu nhiên độc lập, tránh đánh giá scorer chỉ trên các điểm do chính nó chọn. Nếu muốn lập luận lý thuyết mạnh hơn, nghiên cứu sai số dự đoán utility ảnh hưởng thế nào đến `E_q[u]` dưới KL cap và kiểm chứng bound đó thực nghiệm.
