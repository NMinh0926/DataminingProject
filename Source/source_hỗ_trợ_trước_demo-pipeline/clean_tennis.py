from __future__ import annotations
import re
import unicodedata
from pathlib import Path
import pandas as pd
from tqdm import tqdm

try:
    from underthesea import word_tokenize
except ImportError as exc:
    raise ImportError("Thiếu thư viện underthesea. Cài bằng: pip install underthesea") from exc

tqdm.pandas()

# ============================================================
# CONFIG ĐỊNH DẠNG CỘT
# ============================================================
TEXT_COL = "comment"  # Cột chứa câu gốc thời tiết
ASPECT_COLS = ["outlook", "temperature", "humidity", "wind"]  # Các nhãn của bài Tennis

def clean_for_phobert(text: object) -> str:
    """Làm sạch văn bản thô và chạy tách từ tiếng Việt (Segment)."""
    if pd.isna(text):
        return ""
    
    # 1. Chuẩn hóa Unicode NFC và viết thường
    text = unicodedata.normalize("NFC", str(text)).lower().strip()
    if not text:
        return ""
    
    text = re.sub(r"[^0-9a-zA-ZÀ-ỹ\s.,;:?]", " ", text)

    # 2. Xử lý khoảng trắng thừa và các ký tự kéo dài (ví dụ: "nắnggg" -> "nắng")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)

    # 3. Chạy tách từ bằng underthesea
    try:
        segmented_text = word_tokenize(text, format="text")
    except Exception:
        segmented_text = text

    return segmented_text

def process_tennis_dataset(input_file_path: str, output_file_path: str):
    """Đọc file David_Tennis, làm sạch gọn gàng và xuất ra thêm cột text_segmented."""
    input_path = Path(input_file_path)
    output_path = Path(output_file_path)

    if not input_path.exists():
        print(f"[Lỗi] Không tìm thấy file dữ liệu tại: {input_path}")
        return

    print(f"--- BẮT ĐẦU TIỀN XỬ LÝ TẬP TENNIS (KHÔNG DICTIONARY) ---")
    
    # Đọc dữ liệu
    df = pd.read_csv(input_path)
    print(f"[1] Đọc thành công {len(df)} dòng dữ liệu thô.")

    # Chuẩn hóa ID
    if 'id' in df.columns:
        df = df.rename(columns={'id': 'comment_id'})
    elif 'comment_id' not in df.columns:
        df['comment_id'] = range(1, len(df) + 1)

    # Tiến hành tiền xử lý văn bản
    print("[2] Đang tiến hành làm sạch và tách từ (Word Segmentation)...")
    df["text_segmented"] = df[TEXT_COL].progress_apply(clean_for_phobert)

    # Loại bỏ dòng rỗng nếu có
    df = df[df["text_segmented"].str.strip() != ""].copy()

    # Sắp xếp lại thứ tự cột cho đẹp mắt
    existing_aspects = [col for col in ASPECT_COLS if col in df.columns]
    required_cols = ["comment_id", TEXT_COL, "text_segmented"] + existing_aspects
    df = df[required_cols]

    # Đưa các cột còn lại (nếu có) ra phía sau
    remaining_cols = [col for col in df.columns if col not in required_cols]
    df = df[required_cols + remaining_cols]

    # Xuất file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    
    print(f"\n[✓] Xử lý hoàn tất!")
    print(f"-> Số lượng dòng hợp lệ xuất ra: {len(df):,}")
    print(f"-> File kết quả lưu tại: {output_path}")
    print("\n📋 Xem trước kết quả:")
    print(df[["comment_id", "text_segmented", "outlook", "wind"]].head(5).to_string(index=False))

if __name__ == "__main__":
    # Đổi tên file theo đúng thực tế trên máy mày
    INPUT_FILE = "tennis_weather.csv"
    OUTPUT_FILE = "David_Tennis_Segmented.csv"
    
    process_tennis_dataset(INPUT_FILE, OUTPUT_FILE)