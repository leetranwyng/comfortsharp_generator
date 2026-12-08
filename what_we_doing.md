## Handoff cho agent tiếp theo — Tái tạo COMFORT# của SymPL

**Mục tiêu:** Tạo một bộ dữ liệu allocentric VQA giống COMFORT# để chạy lại SymPL và đánh giá một VLM học cách tự sinh symbolic layout. Có hai mục tiêu thực nghiệm khác nhau:

- **Tái lập Bảng 1 của paper:** cần đúng ảnh, câu hỏi, lựa chọn và đáp án mà tác giả đã chấm. Nếu lấy được TSV chứa đầy đủ các trường này, có thể chạy evaluation trực tiếp.
- **Tạo dữ liệu mới để train và test:** có thể dùng Blender để dựng scene theo protocol của paper. Nên gọi bộ này là **COMFORT#-style**, lưu ground truth hình học và chạy lại SymPL trên chính các scene đó làm baseline.

### 1. COMFORT# gốc được sinh như thế nào?

Nhóm SymPL dùng Blender, chọn vật thể từ **12 loại asset**: couch, chair, dog, duck, penguin, laptop, woman, cat, refrigerator, horse, camel và snowman. Mỗi câu hỏi yêu cầu suy luận từ góc nhìn của một vật thể trong scene, gọi là **reference viewer**. Phụ lục B.2 mô tả bốn cách bố trí. [openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Jang_Keep_it_SymPL_CVPR_2026_supplemental.pdf?utm_source=chatgpt.com#page=2)

| Task | Bố trí theo paper | Nhãn có thể tính khi tái tạo |
|---|---|---|
| **Left/Right** | Đặt hai target phía trước viewer. Hỏi target nào nằm bên trái theo hướng nhìn của viewer. | Chiếu vị trí hai target lên trục phải của viewer rồi so sánh. |
| **Closer** | Ba vật nằm gần trên một đường thẳng, viewer ở một đầu. | So sánh khoảng cách từ viewer đến hai target. |
| **Visibility** | Một viewer, một target. Target ở trước hoặc sau viewer. | Dùng dấu của tích vô hướng giữa hướng trước của viewer và vector từ viewer đến target. Đây là quy ước trước/sau trong task này. |
| **Facing** | Ba vật nằm gần trên một đường thẳng, viewer ở giữa. | Chọn target có hướng từ viewer đến nó tạo góc nhỏ hơn với hướng trước của viewer. |

Cột cuối là **cách đề xuất để tạo nhãn từ scene geometry**. Paper báo accuracy lần lượt là **69,00%, 97,33%, 91,41% và 91,50%**. Chưa xác minh được tổng số ảnh hoặc câu hỏi của COMFORT# chính thức. [arxiv.org](https://arxiv.org/html/2602.19117v1?utm_source=chatgpt.com)

### 2. Phát hiện quan trọng nhất trong repo của tác giả

Repo cần xem là **`katehoya/CSE405`**. Đã kiểm tra 15 commit trên `main`. Commit **`cf835f0`** có tiêu đề `Upload COMFORT_VI`. Snapshot **`77a0a29`** vẫn giữ hai generator sau đó bị xóa, nên bắt đầu đọc code ở snapshot này. [Cây mã nguồn tại `77a0a29`](https://github.com/katehoya/CSE405/tree/77a0a29/data_generation) · [Commit upload](https://github.com/katehoya/CSE405/commit/cf835f0)

| File | Nội dung đã xác minh | Giá trị khi tái tạo |
|---|---|---|
| `data_generation/constants.py` | `DEFAULT_DICT` có đúng 12 loại asset, **trùng cả thứ tự** trong phụ lục SymPL. Các config có hướng, kích thước và thông tin đặt vật thể. | Nguồn đầu tiên để lấy quy ước hướng của từng asset. [Code](https://github.com/katehoya/CSE405/blob/77a0a29/data_generation/constants.py) |
| `data_generation/comfort_visibility_config.py` | Tạo `COMFORT_VISIBILITY_VARIATIONS`, có vị trí viewer, góc quay, vị trí target, camera, nhiễu và nhãn `visible`/`not`. | Dấu vết cụ thể nhất của generator **Visibility** cùng thiết kế với COMFORT#. [Code](https://github.com/katehoya/CSE405/blob/77a0a29/data_generation/comfort_visibility_config.py) |
| `data_generation/utils.py` | Có `render_scene_config`, code Blender dùng `bpy`, nạp object/material từ `.blend`, đặt camera và vật thể. | Có thể tái sử dụng phần render sau khi khớp asset và format cấu hình. [Code](https://github.com/katehoya/CSE405/blob/77a0a29/data_generation/utils.py) |
| `data_generation/generate_dataset.py` | Generator cũ có nhánh `comfort_ball`, `comfort_ball2`, `comfort_car_left`, `comfort_car_right`. Chưa thấy nhánh gọi `COMFORT_VISIBILITY_VARIATIONS`. | Cần bổ sung entry point để chạy config Visibility. Khôi phục file đã xóa mới chỉ khôi phục được khung generator. [Code](https://github.com/katehoya/CSE405/blob/77a0a29/data_generation/generate_dataset.py) |
| `generate_dataset.sh` và `gen_script_visibility.py` | Launcher chạy `comfort_ball_noises`. Dù tên file có `visibility`, script TSV tạo câu hỏi về bóng màu, gồm `front_behind`, `closer`, `left_right`, có lật ảnh và đảo option. Ví dụ câu Closer hỏi vật nào gần **camera** hơn. | Đây là bằng chứng về pipeline **COMFORT VI**. Không nên bê nguyên câu hỏi, quy tắc augmentation hay số dòng sang COMFORT# Bảng 1. [Launcher](https://github.com/katehoya/CSE405/blob/77a0a29/generate_dataset.sh) · [Script TSV](https://github.com/katehoya/CSE405/blob/77a0a29/gen_script_visibility.py) |

**Kết luận về provenance:** CSE405 có code liên quan rất sát đến COMFORT# Visibility và có pipeline cho COMFORT VI. Chưa có bằng chứng cho thấy snapshot này là phiên bản end-to-end đã sinh đủ bốn task dùng trong Bảng 1.

### 3. Những gì có thể khôi phục chính xác từ config Visibility

- Code đặt `n = 320` và gọi `sample_unique_triplets(DEFAULT_DICT, n=n, seed=42)`. Mặc dù lấy bộ ba asset, config đặt `addressee=False` và `num_distractors=0`. Hai vật chính được cấu hình là viewer và target.
- Viewer nằm tại `(0, 0, z_ref)`. Góc quay quanh trục đứng được cộng **`+90°` hoặc `−90°` vào hướng chuẩn của chính asset**. Đây là chi tiết dễ làm sai nếu thay mesh.
- Target nằm tại `(-2 + x_noise, var_pose + y_noise, z_target)`, với `var_pose ∈ {−2.5, +2.5}`. `x_noise`, `y_noise` lấy trong `[-0.2, 0.2]`. Góc quay target được cộng một giá trị nguyên ngẫu nhiên từ 0 đến 360°. Camera trong từng variation đặt tại `(12, 0, 3)`.
- 160 variation đầu có nhãn `visible`, 160 variation sau có nhãn `not`. **320 là số cấu hình do đoạn code tạo ra. Số ảnh render, số câu sau augmentation và số câu Visibility chính thức trong Bảng 1 vẫn chưa được xác minh.**
- `seed=42` kiểm soát bước lấy tổ hợp. Các lệnh sinh nhiễu và góc dùng `random` riêng. Muốn tái lập bộ mới qua nhiều lần chạy, phải cố định cả nguồn ngẫu nhiên đó và lưu pose thực tế của từng mẫu. [Config Visibility gốc](https://github.com/katehoya/CSE405/blob/77a0a29/data_generation/comfort_visibility_config.py)

### 4. Những phần còn thiếu và đầu mối lấy dữ liệu gốc

1. **Ba cấu hình Left/Right, Closer và Facing.** Chưa tìm thấy cấu hình đầy đủ dành cho COMFORT# trong lịch sử repo đã kiểm tra. Có thể dựng theo phụ lục, nhưng số scene, phân phối tọa độ/góc, mức nhiễu và quy tắc lọc cuối sẽ là quyết định của bản tái tạo.
2. **Bộ `.blend` đúng phiên bản.** Renderer phụ thuộc vào mesh, material và base scene. `.gitignore` loại nhiều file Blender. Có tên asset trong `constants.py` chưa đủ để bảo đảm render được cùng hình dáng hoặc cùng hướng trước. [Quy tắc ignore](https://github.com/katehoya/CSE405/blob/77a0a29/.gitignore)
3. **Manifest hoặc TSV chính thức.** README của tác giả dẫn đến một TSV có ảnh base64 và thư mục ảnh đã giải mã. **Chưa xác minh nội dung của hai liên kết Drive.** Việc nên làm đầu tiên là đọc header, đếm `category`, kiểm tra một số câu hỏi và tên vật thể. Các câu về bóng màu và khoảng cách đến camera là dấu hiệu của VI; cần tìm đủ các câu từ góc nhìn vật thể cho bốn task trước khi liên hệ file này với Bảng 1. [README](https://github.com/katehoya/CSE405) · [TSV](https://drive.google.com/file/d/1ps5MkChbdEmG5LXE2HpFoN9bduQMWnfG/view?usp=sharing) · [Ảnh đã giải mã](https://drive.google.com/drive/folders/1ep-WO_3_ZVT5rhz2a8fXPJomhKRY9vp8?usp=sharing)

**Hai bộ dễ nhầm:** `sled-umich/COMFORT` trên Hugging Face là COMFORT-BALL và COMFORT-CAR. Có thể dùng chúng cho thí nghiệm riêng. **COMFORT Multi** của SymPL là bộ kiểm tra nhất quán đa góc nhìn; con số **800 ảnh** thuộc bộ Multi. Cả hai đều không cung cấp mẫu số cho COMFORT# Bảng 1. [huggingface.co](https://huggingface.co/datasets/sled-umich/COMFORT/tree/main?utm_source=chatgpt.com)

### 5. Thứ tự triển khai đề xuất

1. **Kiểm tra TSV trên Drive trước khi viết generator.** Nếu đúng bộ Bảng 1, dùng trực tiếp làm test, giữ ngoài tập train.
2. **Dựng pilot Visibility từ config tác giả.** Render vài scene bao phủ cả bốn tổ hợp `ref_rot × var_pose`. Xuất một ảnh chẩn đoán có mũi tên hướng trước trên viewer để kiểm tra quy ước trục. Ảnh dùng làm input cho model giữ nguyên RGB sạch.
3. **Kiểm tra nhãn bằng hai cách độc lập.** So nhãn `visible/not` từ config với nhãn tính từ pose sau khi Blender đã đặt vật thể. Chỉ render hàng loạt khi hai cách khớp. Sau đó thêm ba task còn lại theo phụ lục, ghi rõ tham số nào do mình chọn.
4. **Lưu đủ dữ liệu cho internalization.** Mỗi scene cần có `scene_id`, seed, RGB, camera, object ID, vị trí và hướng từng object, viewer/target, câu hỏi, lựa chọn, đáp án, layout từ geometry và layout SymPL dự đoán từ RGB. Hai layout này phục vụ hai phép đo khác nhau: **student hiểu đúng cảnh đến đâu** và **student bắt chước được SymPL đến đâu**.
5. **Chia theo scene trước khi sinh biến thể.** Giữ mọi góc camera, ảnh flip, câu paraphrase và phiên bản đảo option của cùng scene trong một split. Khi báo kết quả trên bộ tự dựng, chạy **cả SymPL và student trên cùng manifest test**.

**Trạng thái bàn giao:** đã đối chiếu paper, lịch sử commit và các file nguồn nêu trên. Chưa xác nhận TSV trên Drive, chưa chạy render để kiểm tra asset và chưa tạo bộ COMFORT#-style.

## Bối cảnh nghiên cứu — Ta sinh dữ liệu này để làm gì?

Mục tiêu của dự án là **internalize các bước của SymPL vào một VLM duy nhất**. Khi inference, VLM chỉ nhận **một ảnh RGB và một câu hỏi allocentric**. Nó phải tự xác định vật thể được chọn làm điểm nhìn (*viewer*), suy ra vị trí các vật thể khác theo hướng nhìn của viewer, sinh **symbolic layout**, rồi dùng layout đó để trả lời. Các công cụ detection, depth, orientation và renderer của SymPL có thể dùng **offline** để tạo dữ liệu hoặc làm baseline. Student phải tự thực hiện được tác vụ khi chỉ có ảnh và câu hỏi.

Ý tưởng kế thừa từ **SpatialASM** là dạy student qua các bước **`PLAN → IMAGINE → ANSWER`**. Trong dự án này, đích học của `IMAGINE` là **layout của cảnh theo hệ quy chiếu mà câu hỏi yêu cầu**. Ví dụ, với câu *“Từ góc nhìn của con mèo, ghế hay laptop nằm bên trái?”*, `PLAN` phải chọn mèo làm viewer và nhận ra hai target là ghế và laptop. `IMAGINE` phải đặt hai target vào sơ đồ nhìn theo hướng của mèo. `ANSWER` mới chọn tên vật thể. Layout nên có dạng dữ liệu cấu trúc để vừa chấm tự động vừa vẽ lại được.

### Tại sao cần tự sinh COMFORT#-style?

**Bộ COMFORT# chính thức phục vụ việc tái lập kết quả của paper. Bộ COMFORT#-style tự sinh phục vụ việc huấn luyện và kiểm tra từng bước của student.** Ngay cả nếu tác giả gửi đủ ảnh và đáp án chính thức, ta vẫn có lý do sinh tập train riêng: Blender cho biết chính xác viewer đang quay hướng nào và từng target ở đâu. Một nhãn đáp án như `chair` chưa cho biết model có dựng đúng layout hay tình cờ chọn đúng.

Mỗi scene cần tạo ra ba loại dữ liệu:

| Dữ liệu | Dùng để làm gì |
|---|---|
| **Ảnh RGB, câu hỏi, lựa chọn và đáp án** | Train baseline `answer-only` và đo accuracy cuối cùng của mọi pipeline trên cùng câu hỏi. |
| **Viewer, target, pose và layout chuẩn tính từ Blender** | Tạo nhãn `PLAN` và `IMAGINE`. Kiểm tra student chọn đúng viewer chưa, đổi hệ tọa độ đúng chưa và đặt từng target đúng vùng chưa. |
| **Layout và đáp án do SymPL chạy từ RGB** | Đo khả năng student bắt chước SymPL và so cả hai với geometry chuẩn. Nếu SymPL ước lượng sai hướng viewer, ta vẫn có nhãn độc lập để xác định lỗi. |

### Phép thử quyết định

Trên cùng tập scene giữ riêng, chạy **VLM trả lời trực tiếp**, **SymPL đầy đủ** và **student sinh `PLAN → IMAGINE → ANSWER`**. Với mỗi câu, chấm riêng plan, layout và đáp án. Dùng thêm một hàm hình học để đọc layout student: nếu layout dẫn đến đáp án sai nhưng VLM vẫn trả lời đúng, mẫu đó **chưa phải bằng chứng** rằng VLM đã dùng layout thành công.

Một phép thử đặc biệt hữu ích là render **hai ảnh chỉ khác hướng quay của viewer**. Với Visibility, có thể bố trí để target chuyển từ phía trước ra phía sau, buộc layout và đáp án cùng đổi. Với Closer, nếu chỉ xoay viewer tại chỗ thì thứ tự khoảng cách phải giữ nguyên. Giữ cả hai ảnh của mỗi cặp trong cùng split. Phép thử này cho biết student có học được **khi nào hướng nhìn làm thay đổi câu trả lời**.

**Ưu tiên hiện tại:** dùng cấu hình Visibility tìm được trong `katehoya/CSE405` để kiểm chứng toàn bộ chuỗi từ **scene Blender → ảnh RGB → layout chuẩn → câu hỏi và đáp án → đối chiếu với SymPL**. Sau khi chuỗi này chạy đúng mới mở rộng sang Left/Right, Closer và Facing. Nếu lấy được COMFORT# chính thức, giữ nó làm tập test độc lập. **Trạng thái hiện tại vẫn là đã khảo sát mã nguồn và thiết kế thí nghiệm; chưa render dataset hay huấn luyện student.**