# Thiết kế: Robot dựng cốc thẳng đứng bằng học tăng cường trong MuJoCo

Ngày: 2026-12-04

## 1. Mục đích và lý do

Người dùng đang nghiên cứu robot và physical AI. Dự án này để **học học tăng cường (RL) từ bên trong** qua một bài toán thao tác thật, không phải để có một hệ thống chạy cho có.

Bài toán: trên bàn có một chiếc cốc duy nhất (luôn cùng một loại). Cốc có thể đang đứng, nằm ngang hoặc úp ngược. Robot phải nhận ra tư thế cốc, gắp và đặt lại cốc thẳng đứng. Toàn bộ chạy mô phỏng trong MuJoCo, huấn luyện trên CPU.

Thành công nghĩa là: người dùng tự thấy robot học được cách dựng cốc, và hiểu vì sao nó học được.

## 2. Mục tiêu, không phải mục tiêu, phản mục tiêu

**Mục tiêu**
- Một môi trường MuJoCo tự viết (chuẩn Gymnasium) với bộ kẹp và cốc.
- Chính sách điều khiển học hoàn toàn bằng RL, huấn luyện từ đầu.
- Một mạng nhận diện tư thế cốc từ ảnh camera mô phỏng, huấn luyện từ đầu.
- Ghép hai mô hình để robot "nhìn" rồi hành động.
- Xem robot chạy trong cửa sổ MuJoCo và xuất video.

**Không phải mục tiêu**
- Chạy trên robot thật, chuyển từ mô phỏng sang thực tế.
- Nhiều loại cốc, nhiều vật thể.
- Cánh tay robot nhiều khớp, động học ngược.
- Dùng GPU.

**Phản mục tiêu (thất bại dù "chạy được")**
- Động tác gắp hay lật được lập trình sẵn, giấu trong môi trường. Mọi chuyển động của bộ kẹp phải do chính sách sinh ra.
- Dùng bất kỳ mô hình đã huấn luyện sẵn nào (kể cả backbone ImageNet). Thư viện thuật toán thì được dùng.
- Một lần huấn luyện mất nhiều ngày trên CPU.
- Code trừu tượng tới mức người dùng không đọc hiểu được. Code phải ngắn, rõ, có chú thích giải thích lý do của các lựa chọn RL (hàm thưởng, quan sát, hành động).

## 3. Ràng buộc

- Máy: 10 lõi CPU, 30 GB RAM, GPU Intel Arc tích hợp (không CUDA). Linux (Fedora).
- **MuJoCo 4.1.0 từ gói dựng sẵn trên PyPI** (`mujoco==4.1.0`, kéo theo `mujoco-core` và `mujoco-studio`), cài vào `.venv`. Cùng phiên bản với bản C ở `/home/hung/Apps/mujoco/` nên vật lý giống hệt. Không biên dịch. (Người dùng đổi từ phương án biên dịch vào thư viện cục bộ sang phương án này vào 2026-12-06.)
- **Không cài Python vào hệ thống.** Python hệ thống là 3.15 và không có pip. Dùng `uv` (cài vào thư mục người dùng) để tải Python 3.12 do uv quản lý và tạo môi trường ảo `.venv` trong thư mục dự án. Mọi gói cài vào `.venv`.
- Thư viện khác trong `.venv`: `gymnasium`, `stable-baselines3`, `torch` (bản CPU), `tensorboard`, `imageio` để ghi video.
- Xem kết quả: trình xem `mujoco.viewer` trong `.venv` (simulate không chạy được chính sách PyTorch). Cảnh XML cũng phải mở được bằng `/home/hung/Apps/mujoco/bin/simulate` để kiểm tra cảnh độc lập.
- Mỗi bậc huấn luyện RL trên trạng thái nên xong trong khoảng vài giờ. Huấn luyện mạng nhận diện trong vài phút đến dưới một giờ.

## 4. Các hướng đã cân nhắc

1. **RL trên trạng thái mô phỏng.** Chính sách nhận thẳng tư thế cốc từ MuJoCo. Nhanh nhất, nhưng robot không thật sự nhìn.
2. **Hai mô hình nối nhau (đã chọn).** Mạng tích chập nhỏ học có giám sát từ ảnh mô phỏng để đoán tư thế cốc (nhãn lấy miễn phí từ MuJoCo). Kết quả đưa vào chính sách RL của hướng 1. Có cả thị giác lẫn điều khiển, đều tự huấn luyện, chạy được trên CPU.
3. **RL thẳng từ ảnh.** Loại: trên CPU cần nhiều ngày và dễ không hội tụ.

Về cách nối Python với MuJoCo, đã cân nhắc: (a) biên dịch gói Python vào bản C cục bộ (chọn lúc đầu, sau đó bỏ vì gói dựng sẵn 4.1.0 cho Python 3.12 có trên PyPI và vẫn xem được bằng simulate); (a') gói dựng sẵn cùng phiên bản (đã chọn); (b) tự viết lớp ctypes gọi thẳng thư viện C (dễ hỏng, lệch trọng tâm khỏi RL); (c) viết toàn bộ bằng C++ với LibTorch (khối lượng gấp nhiều lần, bỏ được Stable-Baselines3).

Người dùng chọn hướng 2, làm theo thứ tự: hướng 1 trước, sau đó thay đầu vào tư thế cốc bằng dự đoán từ camera. Nhờ vậy khi robot thất bại có thể tách lỗi thị giác khỏi lỗi điều khiển.

## 5. Quyết định của người dùng

- Mục đích là học RL; động tác phải do mô hình tự học.
- Được dùng thư viện (vd. Stable-Baselines3); không dùng mô hình huấn luyện sẵn.
- Hướng 2: thị giác có giám sát + chính sách RL, xây theo thứ tự trạng thái trước, camera sau.
- Một loại cốc, mô phỏng trong MuJoCo, chạy trên CPU.
- Dùng MuJoCo 4.1.0 từ gói dựng sẵn trong `.venv`; bản C ở `/home/hung/Apps/mujoco/` dùng để mở cảnh bằng simulate.
- Môi trường ảo riêng, không cài Python vào hệ thống.
- **Trợ giúp huấn luyện được phép:** (a) một phần các tập bắt đầu khi cốc đã ở trong kẹp hoặc đã được nhấc (học ngược từ cuối); (b) gán lại mục tiêu cho tập thất bại (HER) nếu hợp với thiết kế; (c) critic được xem thêm thông tin mô phỏng mà chính sách không thấy (asymmetric actor-critic). **Không** dùng trình diễn bằng tay hay động tác lập trình sẵn để mồi replay buffer.
- **Phải gắp và nhấc:** đẩy, lăn, hất cốc cho dựng lên không tính là thành công.
- **Khi hết ngân sách thời gian mà chưa đạt:** thu hẹp bài toán trước (vd. cốc nằm theo hướng cố định, vùng vị trí nhỏ hơn), đạt rồi mới nới dần. Không kéo dài huấn luyện vô hạn.

## 6. Thiết kế

### 6.1 Cảnh mô phỏng (đề xuất của Claude)

- **Bàn**: mặt phẳng ngang, ma sát vừa phải.
- **Cốc**: hình trụ rỗng một đầu, không quai. Ghép từ một đĩa đáy và một vòng các hộp mỏng làm thành cốc, để cốc úp và cốc ngửa khác nhau cả về vật lý lẫn hình ảnh. Kích thước cỡ cốc thật (cao ~10 cm, đường kính ~8 cm, ~0,2 kg). Lòng cốc màu tối hơn thành ngoài để camera phân biệt được miệng cốc.
- **Bộ kẹp**: kẹp hai ngón song song "bay tự do", không có cánh tay. Gốc kẹp gắn vào thế giới qua các khớp được điều khiển:
  - 3 khớp tịnh tiến x, y, z;
  - 1 khớp xoay quanh trục đứng (yaw) để thẳng hàng với trục cốc nằm;
  - 1 khớp xoay quanh trục ngang của kẹp (pitch hoặc roll) để lật cốc;
  - 1 khớp cho hai ngón (đóng/mở đồng bộ).
  Mỗi khớp dùng actuator kiểu position để chuyển động mượt và ổn định.
- **Camera**: một camera cố định nhìn chéo xuống bàn (thấy được miệng hoặc đáy cốc).

### 6.2 Tư thế ban đầu của cốc

Ba loại, có ngẫu nhiên hoá:
- **Đứng**: đã đúng. Robot nên không làm đổ cốc; thành công nếu cốc vẫn đứng ở cuối.
- **Nằm ngang**: trục cốc song song mặt bàn, góc yaw của trục ngẫu nhiên, miệng cốc quay về hướng ngẫu nhiên.
- **Úp ngược**: miệng cốc chạm bàn.
Vị trí cốc ngẫu nhiên trong một vùng nhỏ trên bàn (vd. ±10 cm).

### 6.3 Không gian quan sát (bản trạng thái)

- Vị trí kẹp (3), góc yaw và góc lật của kẹp (dạng sin/cos), độ mở ngón (1).
- Vị trí cốc (3), **vector trục cốc** (3: hướng từ đáy tới miệng, đơn vị).
- Vector tương đối kẹp → cốc (3).
- Cờ tiếp xúc ngón–cốc (2), coi như cảm biến chạm trên ngón kẹp (robot thật cũng có).

*Quyết định của Claude:* không đưa vận tốc cốc vào quan sát ngay từ bậc 1, vì camera không đo trực tiếp được. Như vậy không gian quan sát giữ nguyên từ bậc 1 đến bậc 4: chỉ có các trường về cốc (vị trí, vector trục) là đổi nguồn từ mô phỏng sang mạng thị giác.

Vector trục cốc là đại lượng then chốt: nó mã hoá cả ba tư thế và là thứ mạng thị giác sẽ phải dự đoán.

### 6.4 Không gian hành động

Liên tục, chuẩn hoá về [-1, 1]: dịch chuyển nhỏ (delta) cho x, y, z, yaw, góc lật, và lệnh mở/đóng ngón. Delta được giới hạn mỗi bước để chuyển động không giật.

### 6.5 Hàm thưởng (đề xuất ban đầu, sẽ chỉnh khi thử)

Thưởng dày, chia giai đoạn:
- Tiến lại gần cốc (khoảng cách kẹp–cốc giảm).
- Gắp được (cả hai ngón chạm cốc).
- Nhấc cốc khỏi bàn.
- Độ thẳng đứng: tích vô hướng giữa vector trục cốc và trục z hướng lên.
- Thưởng lớn khi thành công.
- Phạt nhỏ mỗi bước và phạt khi cốc rơi khỏi vùng làm việc.

**Thành công**: trong tập, cốc đã được kẹp giữ bằng cả hai ngón và nhấc khỏi bàn (đáy cách bàn > ~2 cm); cuối tập cốc đứng trên bàn, trục cốc lệch trục z dưới ~15°, kẹp đã nhả, cốc ổn định trong N bước liên tiếp. Ngoại lệ: cốc đứng sẵn từ đầu thì chỉ cần không bị làm đổ.

Thưởng cho độ thẳng đứng chỉ tính khi cốc đang được kẹp giữ hoặc đã được nhấc trước đó, để chính sách không học mẹo đẩy/lăn cốc.

### 6.6 Lộ trình huấn luyện theo bậc

| Bậc | Nội dung | Kết quả nhìn thấy |
|---|---|---|
| 0 | Dựng môi trường, chạy hành động ngẫu nhiên, xem trong viewer | Cảnh đúng, vật lý ổn |
| 1 | Học với cốc **nằm ngang** → dựng lên | Video robot dựng cốc |
| 2 | Thêm cốc **úp ngược** và **đứng sẵn**, một chính sách cho cả ba | Video cả ba trường hợp |
| 3 | Sinh dữ liệu ảnh, huấn luyện mạng đoán vector trục cốc và vị trí cốc | Sai số góc trên tập kiểm tra |
| 4 | Ghép: chính sách bậc 2 nhận dự đoán từ camera thay vì trạng thái thật | So sánh tỉ lệ thành công trạng thái vs camera |

Ở bậc 2, nên huấn luyện chính sách với nhiễu trên tư thế cốc để nó chịu được sai số của mạng thị giác ở bậc 4. Có thể tinh chỉnh tiếp chính sách với đầu vào từ camera nếu tỉ lệ thành công tụt nhiều.

### 6.7 Mạng thị giác

- Đầu vào: ảnh RGB nhỏ (vd. 96×96) từ camera cố định.
- Đầu ra: vector trục cốc (3, chuẩn hoá) và vị trí cốc 3D (x, y, z), vì cốc có thể đang được nhấc lên.
- *Quyết định của Claude:* mạng thị giác chạy **ở mọi bước điều khiển**, không chỉ đầu tập, để chính sách có phản hồi trong lúc lật cốc.
- Kiến trúc: CNN nhỏ vài lớp, khởi tạo ngẫu nhiên.
- Dữ liệu: vài chục nghìn ảnh sinh từ MuJoCo. Gồm hai nguồn: (a) cốc đặt ngẫu nhiên trên bàn; (b) ảnh chụp trong lúc chạy chính sách bậc 2 (thêm nhiễu hành động), để có cảnh kẹp che cốc và cốc đang lơ lửng/nghiêng. Có thể ngẫu nhiên hoá nhẹ ánh sáng/màu bàn. Nhãn lấy trực tiếp từ mô phỏng.
- Loss: sai số góc (hoặc cosine) cho vector trục + MSE cho vị trí.

### 6.8 Thuật toán RL (đề xuất của Claude)

Trợ giúp huấn luyện dùng theo mục 5: khởi đầu một phần tập từ trạng thái "cốc trong kẹp", critic xem thêm trạng thái mô phỏng. Tỉ lệ các tập khởi đầu như vậy giảm dần về 0 trong quá trình học.

SAC của Stable-Baselines3 làm thuật toán chính: hiệu quả mẫu tốt cho điều khiển liên tục, phù hợp thao tác vật. Môi trường viết đúng chuẩn Gymnasium nên có thể đổi sang PPO (chạy song song nhiều tiến trình trên 10 lõi) để so sánh.

### 6.9 Sản phẩm bàn giao

- Mã môi trường (XML MuJoCo + lớp Gymnasium).
- Script huấn luyện từng bậc, ghi log TensorBoard, lưu checkpoint.
- Script đánh giá: chạy N tập ngẫu nhiên, in tỉ lệ thành công theo từng loại tư thế, mở viewer MuJoCo hoặc ghi video.
- Script sinh dữ liệu ảnh và huấn luyện mạng thị giác.
- README ngắn bằng tiếng Việt: cách cài, cách chạy từng bậc, giải thích các lựa chọn thiết kế RL.

## 7. Để lại cho người xây dựng

- Kích thước, khối lượng, ma sát chính xác; tham số actuator.
- Trọng số các thành phần thưởng và số bước tối đa mỗi tập.
- Siêu tham số SAC, số bước huấn luyện mỗi bậc.
- Kiến trúc CNN cụ thể, số ảnh, kích thước ảnh.
- Cấu trúc thư mục code.
- Ngưỡng tỉ lệ thành công coi là "đạt" cho từng bậc (đề xuất: ≥ 80% với trạng thái thật, ghi nhận con số thực tế với camera). Nếu chưa đạt sau vài giờ, thu hẹp bài toán theo mục 5.
- Có dùng HER hay không (phụ thuộc cách biểu diễn mục tiêu).
