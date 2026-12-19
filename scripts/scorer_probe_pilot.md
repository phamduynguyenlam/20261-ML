# Kiểm chứng nhỏ: utility và scorer trong `p0(x)c(x)`

## Câu hỏi

Pilot trước tăng accuracy nhẹ khi bật `c`, nhưng Spearman của scorer trên các điểm đã chọn gần 0. Phép kiểm tra này tách hai câu hỏi: (1) utility head-only có đại diện cho cập nhật nhiều bước của task model không; (2) mạng phụ có dự đoán được utility trên các điểm lấy độc lập từ `p0` không. Sau đó thay MLP scorer bằng ridge hồi quy trên cùng replay, rồi chạy lại active learning với cùng ngân sách.

## Giao thức

Từ checkpoint cuối của pilot trước, giữ nguyên model và pool. Trước khi đọc nhãn ứng viên, lấy không hoàn lại 32 điểm/seed MNIST hoặc 16 điểm CIFAR-10 theo `p0` entropy; tính score của mạng phụ hiện có và ridge `alpha=10` fit trên replay đã thu thập trước đó. Sau khi cố định điểm, **chỉ trong chẩn đoán offline**, đọc nhãn của chúng. Đo utility head-only một bước, utility block cuối + head một bước, và mức giảm cross-entropy sau ba bước SGD trên bản sao model đầy đủ, bắt đầu từ đúng checkpoint. Bước thử là `0.001` cho MNIST và `0.00001` cho CIFAR-10; bước `0.001` trên ResNet với từng ảnh riêng gây loss bất ổn nên không dùng trong phân tích. Model ở evaluation mode, BatchNorm và dropout không cập nhật. Đây là phép đo ngắn hạn, **khác** với task model được train lại từ đầu bằng Adam trong active learning.

Có hai phép đo. `same reference` đánh giá loss trên tập validation đã dùng để tạo target của scorer. `fresh reference` đánh giá trên 100 ảnh từ phần validation partition chưa từng được mở nhãn trong pilot; nhãn này chỉ dùng ở chẩn đoán offline, không được dùng chọn mẫu hay train policy. Hai phép đo dùng các mẫu probe khác nhau. Score MLP/ridge được tính *trước* khi biết nhãn probe; utility head-only và block cuối chỉ có thể tính *sau* khi mở nhãn, nên là phép kiểm tra chất lượng target, không phải acquisition score có thể sử dụng trực tiếp.

### Spearman trên probe `p0`

| Dataset / reference | Probe | MLP scorer | Ridge scorer | Head-only utility | Block cuối + head utility |
|---|---:|---:|---:|---:|---:|
| MNIST, same reference, trung bình 3 seed | 32/seed | -0,051 | 0,158 | 0,965 | 0,976 |
| MNIST, fresh reference, trung bình 3 seed | 32/seed | 0,014 | 0,062 | 0,422 | 0,448 |
| CIFAR-10, same reference, seed 0 | 16 | -0,424 | 0,291 | 0,794 | 0,888 |
| CIFAR-10, fresh reference, seed 0 | 16 | 0,126 | 0,018 | 0,335 | 0,403 |

Điểm MNIST từng seed cùng reference: MLP `-0,052/-0,019/-0,081`, ridge `0,190/0,237/0,046`. Với fresh reference: MLP `-0,368/-0,078/0,488`, ridge `-0,114/0,038/0,262`. Trung bình chỉ để tóm tắt, không phải ước lượng chính xác của hiệu ứng quần thể. Tương quan của head-only với cập nhật full model cao khi cùng dùng một validation set, giảm rõ trên reference mới. Điều đó cho thấy reference nhỏ/được dùng lặp lại có thể làm proxy trông tốt hơn thực tế; chưa đủ để quy nguyên nhân duy nhất là overfitting.

Ridge cải thiện ranking trên *same reference* ở cả bốn checkpoint nhưng cải thiện rất yếu và không nhất quán trên fresh reference. Vì vậy không thể suy ra tăng accuracy chỉ từ bảng Spearman.

### Active learning khi thay scorer

Giữ nguyên `p0`, KL cap `0.05`, utility, initial validation labels, task model và cấu hình pilot trước; chỉ thay MLP scorer bằng ridge. `KL=0` vẫn dùng cùng phương pháp nhưng tắt ảnh hưởng của scorer.

| Dataset | KL=0 | MLP scorer | Ridge scorer |
|---|---:|---:|---:|
| MNIST, seed 0 | 77,28% | **77,80%** | 77,23% |
| MNIST, seed 1 | 77,97% | **79,11%** | 78,03% |
| MNIST, seed 2 | 75,63% | 76,20% | **77,22%** |
| MNIST, trung bình 3 seed | 76,96% | **77,70%** | 77,49% |
| CIFAR-10, seed 0 | 31,46% | **32,37%** | 30,66% |

Ridge có tín hiệu ranking tốt hơn trên một proxy, nhưng **không** cải thiện accuracy so với MLP ở pilot này. CIFAR-10 chỉ có một seed. Không nên dùng các kết quả này để khẳng định ưu thế của MLP hay ridge nói chung.

## Diễn giải và quyết định tiếp theo

Kết quả không ủng hộ giả thuyết rằng chỉ cần thay target head-only bằng block cuối + head là đủ để tăng hiệu năng: trên cùng reference, hai target gần nhau; vấn đề lớn hơn là scorer học từ ít dữ liệu và utility không ổn định khi đổi reference. Bản ridge được giữ như một ablation `--adv-scorer ridge`, không được đặt làm mặc định. Chưa triển khai cơ chế mở/tắt `c` theo confidence vì phép đo trên fresh reference chưa cho tín hiệu đủ nhất quán để hiệu chuẩn nó.

Bước tiếp theo có giá trị hơn là tạo target utility trên nhiều reference độc lập hoặc cross-fit từ tập nhãn đã có; sau đó dùng probe lấy theo `p0` *trong ngân sách* để ước lượng `Cov_p0(u,s)` trước khi tăng mức tilt. Phải đối chiếu utility đó với lợi ích sau retrain thật và accuracy theo nhiều seed. Gradient trên nhiều checkpoint có liên hệ với [TracIn](https://proceedings.neurips.cc/paper_files/paper/2020/hash/e6385d39ec9394f2f3a354d9d2b88eec-Abstract.html), nhưng phép thử này không triển khai TracIn đầy đủ.

## Chạy lại và giới hạn

Mã probe: `python -m scripts.probe_prior_utility --checkpoint results/adv_pilot_mnist_advantage_seed0/checkpoint.pt --probes 32 --steps 3 --scale 0.001 --probe-stream 2 --fresh-reference 100 --output results/probe_prior_utility/mnist_seed0_fresh.csv`. Với CIFAR-10, dùng checkpoint `results/adv_pilot_cifar10_advantage20_seed0/checkpoint.pt`, `--probes 16 --scale 0.00001`. Các file CSV/JSON trong `results/probe_prior_utility/` lưu từng điểm và summary; dùng các file `*_ridge` và `*_fresh` cho bảng trên. Chạy ridge AL bằng lệnh trong `scripts/prior_advantage_pilot.md`, thêm `--adv-scorer ridge` và output riêng.

Probe offline đã đọc thêm nhãn ngoài ngân sách thực nghiệm để **đánh giá giả thuyết**, không phải để báo accuracy của một chính sách được phép truy cập các nhãn đó. Ba bước SGD ở evaluation mode không tái hiện quy trình train Adam từ đầu. Cỡ probe nhỏ, đặc biệt CIFAR-10 chỉ 16 điểm. Các lựa chọn ridge và reference mới được đưa ra sau khi xem pilot đầu, nên toàn bộ đây là nghiên cứu thăm dò.
