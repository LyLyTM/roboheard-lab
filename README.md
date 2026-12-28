# roboheard-lab

Mô hình đồ chơi **exact bằng phân số** (`fractions.Fraction`, thư viện
chuẩn thuần) về **nhận dạng tiếng nói đa người nói audio-visual trên
robot dịch vụ di động**: chồng tiếng, echo từ chính giọng robot, nhiễu
chuyển động, che khuất hình ảnh, mảng 6 micro / 6 camera, và ngân sách
độ trễ offline-vs-streaming.

Lấy cảm hứng **chỉ từ abstract** của arXiv:2612.40614 — *RoboHEARD: An
Audio-Visual Dataset for Multi-Speaker Speech Recognition in Real-World
Human-Robot Interaction* (Wang Xiang và 10 đồng tác giả, nộp
24/12/2026): robot dịch vụ thật với mảng 6 micro + 6 camera, 62,75 giờ
tiếng Quan Thoại đa phương thức, 91 người tham gia, 314 phiên, hai bối
cảnh bạn đồng hành tại nhà và hỗ trợ điều hướng/mua sắm; thách thức là
vị trí người–robot thay đổi, chồng tiếng, echo âm học và nhiễu chuyển
động của chính robot, che khuất hình ảnh; baseline offline và streaming
đánh giá chung độ chính xác, gán người nói và độ trễ.

> Lab này **không** tái lập dataset, baseline hay số đo của bài báo. Nó
> hình thức hoá các cơ chế xung quanh bằng số exact để kiểm chứng.

## Mô hình

Mỗi khung hình: `K` người, mỗi người nói với xác suất `p` độc lập;
robot nói (nguồn echo) với xác suất `q`. Nhận dạng chỉ-audio có lỗi nền
`e0`, phạt chồng tiếng `a` mỗi người nói thêm, phạt echo `b` (AEC nhân
hệ số dư `r`), nhiễu chuyển động `m` trên tỉ lệ khung `f`. Fusion
audio-visual gỡ tỉ lệ `g` của phạt chồng tiếng khi thấy mặt (xác suất
`1−o`), nhưng khung bị che khuất (`o`) lại cộng phạt nhầm lẫn `c` —
gắn môi sai người vào tiếng.

## Phát hiện chính (benchmark 10 bảng, 24 test)

1. **Chồng tiếng tăng rất nhanh theo số người:** `p=1/4` mỗi người,
   P(≥2 người cùng nói) là 6,25% → 15,62% → 26,17% → 36,72% → 46,61%
   tại K=2..6. Tính theo **thời gian có tiếng nói** (cách dataset hay
   báo cáo) còn cao hơn hẳn: 14,29% → 56,70% — cùng một hiện tượng,
   hai con số khác nhau gấp đôi tuỳ mẫu số.
2. **Giọng robot là một nguồn chồng tiếng nữa:** K=3, `q=0 → 1/5 → 2/5`
   đưa P(≥2 nguồn tính cả robot) từ 15,62% lên 24,06% rồi 32,50%.
   Robot càng nói nhiều, bài toán càng khó — kể cả trước khi xét echo.
3. **AEC hoàn hảo vẫn có sàn cứng:** lỗi audio 21,95% (K=3, p=1/4,
   q=1/5) giảm xuống sàn 15,95% khi `r=0`, không thấp hơn được, vì
   chồng tiếng người–người không bị AEC chạm tới. Khử echo của mình
   chỉ gỡ phần mình gây ra.
4. **Fusion hình ảnh chỉ thắng khi che khuất đủ thấp:** lãi fusion
   tuyến tính theo `o`, hoà vốn tại `o* = 33/107 ≈ 30,84%`
   (g=3/4, c=1/10). Che khuất 1/2 thì fusion **tệ hơn** audio-only
   2,77 điểm; che khuất hoàn toàn tệ hơn đúng `c`. Census lưới
   p×o (K=3): fusion thắng 10/25 ô, thua 15/25.
5. **Mảng micro bị chặn bởi tương quan nhiễu:** phương sai nhiễu của
   trung bình 6 micro là `(1+5ρ)/6`: ρ=0 cho 1/6, ρ=1/5 cho 1/3,
   ρ=1 cho 1 (không giảm chút nào). 600 micro tại ρ=1/5 vẫn trên sàn
   1/5 — echo của robot thu giống hệt ở mọi micro thì thêm micro
   không cứu được.
6. **6 camera bị chặn bởi che khuất common-mode:** che khuất độc lập
   o=1/2 thì 6 camera thấy mặt 98,44%; nhưng nếu 1/4 trường hợp người
   quay lưng khỏi robot (mọi camera cùng mù) thì trần chỉ còn 73,83%,
   và vô hạn camera cũng không qua được 75%. 6 camera × 60° mới phủ
   kín vòng tròn.
7. **"Ai nói" là nửa bài toán:** độ chính xác gán người nói
   `1/(1+(K−1)s)` tại s=1/4 rơi 80% → 44,44% khi K=2→6; transcript
   hoàn hảo mà gán người tung đồng xu vẫn lỗi gán 25% theo metric
   kiểu tcpCER.
8. **Streaming mua độ chính xác bằng độ trễ, tỉ giá 1-1:** lookahead
   0 → 4 giây đưa lỗi 50% → 34% nhưng độ trễ 1,2 → 5,2 giây. Ngân
   sách trễ 2 giây (chunk 1s + tính toán 0,2s) chỉ còn 0,8s lookahead,
   lỗi tốt nhất 41,11% — xa mức offline. Lãi biên giảm dần trong khi
   giá trễ tuyến tính.
9. **Quy mô dataset:** 62,75 giờ / 314 phiên ≈ 11,99 phút/phiên;
   0,690 giờ/người tham gia — phiên ngắn, nhiều người, đúng kiểu
   tương tác robot thật chứ không phải thu âm phòng thu dài.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 benchmarks/run_benchmarks.py    # 10 bảng benchmark
```

## English summary

Exact-rational (`fractions.Fraction`, stdlib-only) toy model of
multi-speaker audio-visual speech recognition on a mobile service
robot, inspired only by the abstract of arXiv:2612.40614 (RoboHEARD:
6-microphone array + 6 cameras, 62.75 h, 91 participants, 314
sessions). Findings: overlap probability grows steeply with speaker
count and doubles when measured as a share of speech time rather than
frames; the robot's own voice is an extra overlapping source; perfect
echo cancellation has a hard floor set by human-human overlap; visual
fusion only helps below a breakeven occlusion rate (33/107 in the toy
parameters) and hurts above it; microphone arrays are floored by noise
correlation and camera arrays by common-mode occlusion, so more
sensors cannot fix either; speaker attribution is half the metric;
streaming lookahead buys accuracy one-for-one with latency.

## Giấy phép

MIT — xem `LICENSE`.
