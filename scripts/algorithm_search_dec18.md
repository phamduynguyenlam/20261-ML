# Tiếp tục phát triển prior `p0(x)c(x)` — pilot 18/12/2026

## Quyết định sau các phép thử nhỏ

Giữ `decal-advantage` làm **ứng viên chính**. Đây là phiên bản đã mô tả và cài đặt trong [prior_advantage_pilot.md](prior_advantage_pilot.md): `p0` là entropy trên pool, `c(x)=exp(λs(x))`, `s` học từ mức giảm validation cross-entropy sau một bước cập nhật tuyến tính ảo, và `λ` được chọn sao cho `KL(qλ || p0) ≤ 0.05`. Tập validation có nhãn tách khỏi train và được **tính vào tổng ngân sách nhãn**. Code không dùng nhãn test để chọn mẫu.

### CIFAR-10: lặp lại trên ba seed

ResNet18 sẵn có của repo, 500 nhãn train + 100 validation ban đầu, query 100 nhãn/vòng, tổng ngân sách 800, pool 5.000, tối đa 20 epoch/vòng, không augmentation. Accuracy test ở ngân sách cuối:

| Seed | Entropy top xác định | `decal-advantage`, KL 0 | `decal-advantage`, KL 0.05 | Tác dụng riêng của `c` |
|---:|---:|---:|---:|---:|
| 0 | 29.60% | 31.46% | 32.37% | +0.91 điểm % |
| 1 | 29.07% | 31.75% | 31.32% | −0.43 điểm % |
| 2 | 29.06% | 29.94% | 31.03% | +1.09 điểm % |
| **Trung bình** | **29.24%** | **31.05%** | **31.57%** | **+0.52 điểm %** |

Seed 0 lấy từ pilot trước; seed 1–2 được chạy thêm với đúng kiến trúc, pool, ngân sách và siêu tham số. Entropy seed 1–2 chạy với `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` để tránh tranh chấp CPU, còn nhánh advantage dùng thiết lập thread mặc định. Điều này làm accuracy round 0 hơi khác dù cùng seed và split; kết quả là **tín hiệu thăm dò**, chưa là so sánh đã kiểm soát hết sai số số học. Chỉ có ba seed, hai vòng query, và cấu hình đã được chọn sau khi xem nhiều kết quả pilot; không nên coi +2.33 điểm là ước lượng không thiên lệch cho mọi setting.

Đã lặp lại ablation `--adv-target-kl 0` ở cả ba seed. Trong seed 1–2, hai nhánh `KL=0` và `KL=0.05` có accuracy trùng chính xác trước vòng query có guidance, nên chênh lệch cuối là phép đối chứng trực tiếp cho `c` trong quy trình này. `c` đổi phân phối query thật: KL cuối so với prior khoảng 0.04 và total variation khoảng 0.11–0.12. Tuy nhiên lợi ích riêng của `c` chỉ **+0.52 điểm phần trăm trung bình**, dương ở hai seed và âm ở một seed. Khoảng **+1.81 điểm** trong mức +2.33 điểm so với entropy top đến từ nhánh `KL=0`: chính sách lấy mẫu stochastic theo `p0` thay cho top entropy xác định, cộng với những chi tiết quy trình khác. Không được quy toàn bộ +2.33 điểm cho scorer. `KL=0` là đối chứng chính cho phần scorer; cần thêm baseline entropy stochastic thuần túy để đối chiếu thời gian và cơ chế.

## Các nhánh đã thử nhưng không tăng ổn định

| Nhánh | Thay đổi trong `p0*c` | Kết quả cuối |
|---|---|---|
| Phạt cosine với batch đang chọn | `s(x)` trừ độ giống embedding lớn nhất với điểm đã chọn, rồi hiệu chỉnh KL mỗi bước | MNIST MLP ba seed: 77.04% trung bình, so với 77.70% của advantage gốc; CIFAR seed 0: 29.03% so với 32.37%. |
| Lookahead entropy trên reference **không nhãn** | Trong top `5B` entropy, `s(x)` là kỳ vọng mức giảm entropy reference sau một bước cập nhật head ảo, tích phân theo nhãn dự đoán; vẫn dùng KL 0.05 | MNIST **không dùng validation labels**, 100 nhãn đầu, tổng 180: 76.50% trung bình ba seed, so với 76.71% của entropy top cùng ngân sách. Seed 0 hơn 2.34 điểm, seed 1 kém 2.63 điểm, seed 2 kém 0.34 điểm. |
| Entropy top 100 stochastic, không scorer | Lấy ngẫu nhiên trong top entropy | MNIST với ngân sách có validation như pilot gốc: 77.53% trung bình, gần 77.70% của advantage. |
| Reference cân bằng lớp | Cân bằng số nhãn mỗi lớp khi đo utility trên validation | Fresh-probe ranking tốt hơn ở một seed MNIST, kém hơn ở hai seed; chưa tích hợp vào policy. |
| MC dropout teacher và BALD | Ước lượng expected gradient bằng dự đoán nhiều lần dropout | Fresh-probe ranking không nhất quán; chưa tích hợp vào policy. |

Các phép thử probe offline đọc nhãn ứng viên sau khi đã cố định tập probe, chỉ để đo chất lượng proxy; chúng **không** được dùng làm nhãn acquisition. Các nhánh đã thử trên MNIST dùng seed 0–2 và cùng task MLP của repo. Số seed và ngân sách nhỏ nên chỉ dùng để loại giả thuyết yếu trong pilot, không chứng minh chúng luôn kém.

## Giải thích lý thuyết và nguồn

Với score `s`, phép tilt `qλ(x) ∝ p0(x)exp(λs(x))` là nghiệm của tối ưu expected score có ràng buộc KL trên cùng support. Điều này chứng minh `c` *có thể tác động* mà vẫn giữ policy gần entropy prior; nó không chứng minh score tương quan với utility thật. Trong [scorer_probe_pilot.md](scorer_probe_pilot.md), Spearman của MLP scorer trên các điểm probe độc lập gần 0, và tương quan giữa head-only utility với cập nhật full model giảm khi chuyển sang reference mới. Vì vậy kết quả accuracy cần được xác nhận trên nhiều seed/budget hơn, dù CIFAR pilot hiện tại đạt mức tăng mong muốn.

Học utility query có tiền lệ ở [Learning Active Learning](https://proceedings.neurips.cc/paper/2017/hash/8ca8da41fe1ebc8d3ca31dc14f5fc56c-Abstract.html). Mục tiêu validation liên quan [GLISTER](https://arxiv.org/abs/2012.10630); lookahead một hoặc nhiều bước cũng đã được nghiên cứu trong [Making Look-Ahead Active Learning Strategies Practical](https://proceedings.neurips.cc/paper_files/paper/2022/file/5132940b1bced8a7b28e9695d49d435a-Paper-Conference.pdf). Phạt tương đồng trong batch có quan hệ với động cơ đa dạng của [BADGE](https://openreview.net/pdf?id=ryghZJBKPS). Novelty có thể trình bày ở **cách ghép và ablation trong phạm vi dự án**, không nên tuyên bố từng thành phần là mới toàn cầu. Không nhánh nào dùng graph.

## Tái lập

Lệnh advantage CIFAR-10 (thay `--seed` và thư mục output cho ba seed):

```powershell
& 'C:\Users\Lenovo\miniconda3\envs\htr\python.exe' run.py --data CIFAR10 --model resnet --alg decal-advantage --nStart 500 --initial-val 100 --nQuery 100 --nEnd 800 --rounds 2 --trunc 5000 --max-epochs 20 --lr 0.001 --dropout 0.5 --aug 0 --ocil-warmup-rounds 1 --adv-target-kl 0.05 --seed 1 --device cpu --output results/replicate_cifar10_advantage_seed1
```

Entropy dùng cùng lệnh với `--alg entropy`, output riêng. Để chạy ablation `c`, giữ `--alg decal-advantage` và đổi `--adv-target-kl 0`. Raw outputs nằm trong `results/adv_pilot_*`, `results/replicate_cifar10_*`, `results/diverse_pilot_*`, `results/lookahead_*`, `results/topk_pilot_*`. Lệnh test code: `python -m unittest tests.test_prior_advantage tests.test_lookahead_prior tests.test_conditional_improvement tests.test_decal_no_classifier`.

## Bước đánh giá kế tiếp

Khóa trước cấu hình, chạy thêm seed và ít nhất một ngân sách nhãn khác; báo learning curve và khoảng tin cậy paired. So với entropy stochastic có cùng `p0` để xác định mức tăng từ lấy mẫu ngẫu nhiên. Hướng tiếp theo để làm **`c` mạnh hơn** là thay target/validation reference theo bằng chứng probe: tạo utility trên nhiều reference độc lập hoặc cross-fit, rồi chỉ nghiêng phân phối khi một kiểm tra ngoài replay cho thấy score dự đoán có tương quan dương với utility. Cần kiểm tra bằng retrain thực, không chỉ một bước cập nhật head. Đây là hướng **chưa được xác nhận bằng accuracy** và không nên trình bày như kết quả đạt 2–3 điểm từ riêng `c`.
