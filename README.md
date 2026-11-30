# Vietnamese OCR Pipeline (PaddleOCR + VietOCR Finetune + Hybrid GA-PSO)

## 1. Giới thiệu
Dự án xây dựng quy trình nhận dạng văn bản tiếng Việt **End-to-End** từ ảnh trang tài liệu, hóa đơn hoặc văn bản mờ/nghiêng, kết hợp 3 thành phần:
1. **Text Detection (`PaddleOCR` — `PP-OCRv5 Mobile` ONNX):** Tự động phát hiện và tách từng dòng chữ, kèm lọc khung nhiễu tương đối theo chiều cao trung vị (`median_h`) và cắt xoay phối cảnh (`warpPerspective`).
2. **Text Recognition (`VietOCR` Finetune):** Hỗ trợ tự finetune mô hình **`vgg_transformer`** hoặc **`vgg_seq2seq`** trên GPU cá nhân (đã tối ưu `batch_size = 8` cho GPU 4 GB VRAM).
3. **Tối ưu tiền xử lý (`Hybrid GA-PSO`):** Tự động tìm bộ 4 tham số tiền xử lý ảnh đầu vào (`clahe_clip`, `sharpen`, `gamma`, `pad_ratio`) nhằm tối thiểu hóa **WER (Word Error Rate)** / tăng **Word Accuracy**.

---

## 2. Dataset & Cách sử dụng hỗn hợp 2 bộ dữ liệu
Để giữ repository gọn nhẹ, dữ liệu gốc không được đưa lên GitHub. Bạn tải 2 bộ dữ liệu từ Kaggle và đặt vào thư mục `train folder/` (hoặc chỉnh đường dẫn `DATA_ROOT` ở Cell 1 của [train_finetune.ipynb](train_finetune.ipynb)) theo đúng cấu trúc sau:

```text
vietocr/
└── train folder/
    ├── archive/                          # Bộ MC-OCR (ảnh hóa đơn chụp thực tế)
    │   ├── text_recognition_mcocr_data/
    │   ├── text_recognition_train_data.txt
    │   └── text_recognition_val_data.txt
    └── vietnamese_ocr/                   # Bộ 60,300 ảnh chữ mờ nét, in nghiêng
        ├── images/
        └── vietnamese_ocr.json
```
- **MC-OCR (Hóa đơn tiếng Việt thực tế — Kaggle):** *(điền link Kaggle của bạn tại đây)*
- **Vietnamese OCR (60,300 ảnh chữ mờ nét, in nghiêng — Kaggle):** *(điền link Kaggle của bạn tại đây)*

**Chiến lược trộn hỗn hợp 2 dataset khi Finetune (tự động thực hiện tại Cell 2 của [train_finetune.ipynb](train_finetune.ipynb)):**
- **Tập Train hỗn hợp (`15,285` ảnh):** Gộp toàn bộ **`5,285` ảnh thực tế** từ `MC-OCR (archive)` + **`10,000` ảnh mờ nét/in nghiêng** trích ngẫu nhiên từ `Vietnamese OCR`. Việc giữ tỷ lệ cân đối này giúp mô hình tăng khả năng đọc chữ mờ/nghiêng mà không bị lệch (overfit) khỏi ảnh chụp thực tế.
- **Tập Validation hỗn hợp (`2,300` ảnh):** Gộp **`1,300` ảnh val thực tế** (`archive`) + **`1,000` ảnh val mờ nét/in nghiêng** (`vietnamese_ocr`, tách riêng không trùng tập train).
- Code chỉ tạo file `.txt` chứa đường dẫn tương đối (`finetune_train.txt`, `finetune_val.txt`) và tự động lọc ký tự ngoài `vocab`, **không copy nhân bản file ảnh** nên rất tiết kiệm dung lượng ổ cứng.

**Nếu muốn tự train trên Dataset riêng của bạn:**
1. Chuẩn bị 1 thư mục chứa các ảnh dòng chữ đã cắt sẵn, kèm 2 file nhãn đặt tên là `finetune_train.txt` và `finetune_val.txt` theo định dạng: `<đường_dẫn_ảnh_tương_đối>\t<nhãn_chữ>` (phân tách bằng ký tự Tab `\t`).
2. Tại Cell 1 của [train_finetune.ipynb](train_finetune.ipynb), trỏ `DATA_ROOT` vào thư mục dữ liệu của bạn và đặt `REBUILD_LMDB = True`.
3. **Bỏ qua Cell 2** (chỉ chạy **Cell 1 → Cell 4**) để huấn luyện trực tiếp trên dữ liệu riêng của bạn.

---

## 3. Cách Setup
Clone repository và cài đặt các thư viện cần thiết (khuyến nghị Python 3.10+):
```bash
git clone <link-repo-cua-ban>
cd vietocr
pip install -e .
pip install rapidocr onnxruntime shapely prefetch_generator matplotlib
```
*(Nếu dùng GPU NVIDIA, cài đặt PyTorch bản hỗ trợ CUDA tương thích với driver của máy theo hướng dẫn tại [pytorch.org](https://pytorch.org/)).*

---

## 4. Cách chạy
Thực hiện tuần tự qua các notebook sau:

1. **Bước 1 — Tự Finetune mô hình ([train_finetune.ipynb](train_finetune.ipynb)):**
   - Tại Cell 1, chọn `DEVICE` (`cuda:0` hoặc `cpu`) và `MODEL_NAME` (`vgg_transformer` hoặc `vgg_seq2seq`).
   - Chạy lần lượt từ Cell 1 → Cell 5 để gộp dữ liệu, đo mốc gốc, train trên GPU, vẽ biểu đồ Loss/Accuracy và xuất trọng số vào `./weights/<model>_finetuned.pth`.
   - *(Có thể dùng [compare_models.ipynb](compare_models.ipynb) để kiểm tra thêm các chỉ số `Full Sequence`, `Per-Char`, `WER` và `Word Accuracy`).*

2. **Bước 2 — Tối ưu bộ lọc ảnh bằng Hybrid GA-PSO ([optimize_gapso.ipynb](optimize_gapso.ipynb)):**
   - Chạy thuật toán lai GA-PSO tìm bộ tham số tối ưu `WER`, kiểm chứng chéo trên 200 ảnh độc lập và lưu cấu hình tại `model_output/best_gapso_params*.json`.

3. **Bước 3 — Chạy Pipeline hoàn chỉnh ([ocr_pipeline.ipynb](ocr_pipeline.ipynb)):**
   - Kết hợp **PaddleOCR (`PP-OCRv5 Mobile`)** + **bộ lọc `Hybrid GA-PSO`** + **`VietOCR` đã finetune**.
   - Đặt đường dẫn ảnh cần đọc vào `IMG_PATH` ở Cell 1 rồi chạy hết 3 cell. Đầu ra gồm ảnh đánh số dòng (`model_output/pipeline_detected.jpg`) và văn bản trích xuất (`model_output/pipeline_result.txt`).

---

## 5. Kết quả thực nghiệm

### 5.1. Kết quả Finetune & Tối ưu `Hybrid GA-PSO` (`vgg_transformer`)
Huấn luyện trên GPU **RTX 3050 4GB** (`batch_size = 8`, `iters = 3,000`, `max_lr = 0.0003`, tập train gộp `15,285` ảnh):

| Giai đoạn / Tập kiểm thử | Chỉ số | Kết quả đạt được |
| :--- | :--- | :---: |
| **Finetune (`train_finetune_vgg_transformer.log`)** | `valid loss` (`500 → 3000` iters) | `0.706 → 0.638` |
| **Finetune (tập val gộp `2,300` ảnh)** | `Full Sequence` (`500 → 3000` iters) | `39.80% → 59.87%` |
| **Finetune (tập val gộp `2,300` ảnh)** | `Per-Char` (`500 → 3000` iters) | `79.86% → 86.59%` |
| **Đánh giá riêng `Archive` (200 ảnh)** | `Full Sequence` | `67.00%` (134/200) |
| **Đánh giá riêng `Vietnamese OCR` (200 ảnh)** | `Full Sequence` | `42.50%` (85/200) |
| **Kiểm chứng GA-PSO (200 ảnh độc lập)** | `WER` (Trước → Sau GA-PSO) | `17.82% → 17.65%` |
| **Kiểm chứng GA-PSO (200 ảnh độc lập)** | `Word Accuracy` | `82.18% → 82.35%` |

- Bộ tham số GA-PSO tối ưu cho `vgg_transformer`: `clahe_clip = 0.0`, `sharpen = 0.0`, `gamma = 1.0645`, `pad_ratio = 0.0`.

### 5.2. Đầu ra thực tế từ Pipeline ([ocr_pipeline.ipynb](ocr_pipeline.ipynb))
Ảnh phát hiện khung dòng ([pipeline_detected.jpg](model_output/pipeline_detected.jpg)) và trích đoạn văn bản nhận dạng được ([pipeline_result.txt](model_output/pipeline_result.txt)):

![Kết quả nhận diện khung dòng của Pipeline](model_output/pipeline_detected.jpg)

```text
1. Dịch
2. Bây giờ hiện đang là mùa hè, và dây là cơ hội để tôi có thể dành thời gian cho hoạt động
3. yêu thích của mình - đọc sách. Nó đã là sở thích của tôi kề từ khỉ tôi chỉ là một đứa trẻ
4. nhưng dạo gần đây tôi hiếm khi có thời gian thoải mái để đọc sách bời vì tôi có rất nhiều trước
5. việc ở trường phải làm. Tôi thường dành thời gian ngồi trên xe buýt để đọc một vài trang
6. sách, nhưng nó để lại một cảm giác rất khó chịu bởi vì tôi phải ngừng việc đọc ngay khi
7. tôi bước xuống xe. Hiện tại trường học đang tạm thời kết thúc, tôi có thể nằm trên giường
8. và đọc những cuốn tiều thuyết yêu thích nhất hàng giờ liền. Tôi có một bộ sưu tập sách
9. trong nước và quốc tế, và tôi rất tự hào về nó. Những thể loại xuất hiện nhiều nhất trên
10. giá sách của tôi là truyện tưởng tượng, khoa học viễn tưởng, trinh thám và truyện tranh
11. Mỗi loại sách cho tôi những cảm giác và suy nghĩ hoàn toàn khác nhau, vậy nên đọc sách
12. là một điều rất thú vị với tôi. Tôi đọc hầu hết những quyền bán chạy nhất ở thời điểm này
13. trên mạng, nhưng tôi chỉ mua những quyền nào tôi thật sự thích. Một vài bộ truyện yêu ngo
14. thích nhất của tôi là Harry Potter, Game of Thrones, Cuốn theo chiều gió, Sherlock
15. Holmes. v. v. Hiện tại kệ sách trong phòng thậm chi đã lớn hơn giường của tôi, và
16. mẹ tôi hay nói rắng một ngày nào đó đồng sách kia sẽ đáng giá hơn cả căn nhà của chúng trước
17. tôi. Đọc sách là một thói quen tốt, nhưng tôi biết còn có phụ huynh buộc con họ phải chú
18. ý nhiều đến sách giáo khoa hơn là những câu truyện không có thật này. Tôi thật may mẫn
19. khi bố mẹ hoàn toàn ủng hộ sở thích này, vậy nên tôi sẽ không bao giờ ngừng đọc sách
```

---

## 6. Tham khảo & Bản quyền
- Dự án được xây dựng và phát triển dựa trên mã nguồn gốc **VietOCR** của tác giả **pbcquoc** ([github.com/pbcquoc/vietocr](https://github.com/pbcquoc/vietocr)) theo giấy phép **Apache 2.0 License** ([LICENSE](LICENSE)).
- Phần Text Detection sử dụng **RapidOCR / PP-OCRv5 ONNX** ([github.com/RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR)).
