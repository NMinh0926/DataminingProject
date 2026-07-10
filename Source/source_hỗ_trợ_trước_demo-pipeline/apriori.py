import pandas as pd
import itertools

def run_apriori_and_rules(transactions, min_support=0.05, min_confidence=0.6):
    """
    Hàm tự xây dựng thuật toán Apriori và Association Rules 
    mô phỏng chính xác kết quả của thư viện mlxtend.
    """
    N = len(transactions)
    if N == 0:
        return pd.DataFrame()
    
    # Chuyển đổi các transaction sang dạng set để tối ưu tốc độ kiểm tra tập con
    tx_sets = [set(t) for t in transactions]
    
    # Lấy toàn bộ các item duy nhất
    all_items = set()
    for t in tx_sets:
        all_items.update(t)
        
    frequent_itemsets = {}
    
    # --- Bước 1: Tìm các tập phổ biến kích thước 1 (L1) ---
    c1 = {frozenset([item]): sum(1 for t in tx_sets if item in t) / N for item in all_items}
    l1 = {k: v for k, v in c1.items() if v >= min_support}
    frequent_itemsets.update(l1)
    
    current_lk = l1
    k = 2
    while current_lk:
        # Tạo danh sách ứng viên kích thước k từ L(k-1)
        lk_items = set()
        for itemset in current_lk.keys():
            lk_items.update(itemset)
            
        candidates = set(frozenset(c) for c in itertools.combinations(lk_items, k))
        
        next_lk = {}
        for c in candidates:
            # Tối ưu hóa: Kiểm tra xem tất cả các tập con kích thước k-1 có phổ biến không
            subsets_frequent = True
            for sub in itertools.combinations(c, k-1):
                if frozenset(sub) not in frequent_itemsets:
                    subsets_frequent = False
                    break
            if not subsets_frequent:
                continue
                
            # Tính độ hỗ trợ (Support)
            count = sum(1 for t in tx_sets if c.issubset(t))
            support = count / N
            if support >= min_support:
                next_lk[c] = support
                
        if not next_lk:
            break
            
        frequent_itemsets.update(next_lk)
        current_lk = next_lk
        k += 1

    # --- Bước 2: Sinh Luật kết hợp (Association Rules) ---
    rules = []
    for itemset, support in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        items = list(itemset)
        for r in range(1, len(items)):
            for antecedents in itertools.combinations(items, r):
                antecedents = frozenset(antecedents)
                consequents = itemset - antecedents
                
                ant_support = frequent_itemsets[antecedents]
                con_support = frequent_itemsets[consequents]
                
                # Tính độ tin cậy (Confidence)
                confidence = support / ant_support
                if confidence >= min_confidence:
                    lift = support / (ant_support * con_support)
                    leverage = support - (ant_support * con_support)
                    conviction = (1 - con_support) / (1 - confidence) if confidence < 1 else float('inf')
                    
                    rules.append({
                        'antecedents': antecedents,
                        'consequents': consequents,
                        'antecedent support': ant_support,
                        'consequent support': con_support,
                        'support': support,
                        'confidence': confidence,
                        'lift': lift,
                        'leverage': leverage,
                        'conviction': conviction
                    })
                    
    return pd.DataFrame(rules)

# =========================================================
# 1. Đọc dữ liệu đầu vào
# =========================================================
# Tự động chọn file dữ liệu và đồng bộ hóa tên cột sentiment
try:
    df = pd.read_csv("phobert_predictions.csv")
except FileNotFoundError:
    df = pd.read_csv("manual_review_3000_multi_aspect_final_checked_pass5_100pct_reviewed.csv")

sentiment_col = "predicted_sentiment" if "predicted_sentiment" in df.columns else "sentiment"

# =========================================================
# 2. Loại bỏ các dòng có sentiment = NEU
# =========================================================
df = df[df[sentiment_col] != "NEU"].copy()

# =========================================================
# 3. Tạo chuỗi liên kết: item = aspect + '_' + sentiment
# =========================================================
df["item"] = df["aspect"].astype(str) + "_" + df[sentiment_col].astype(str)

# =========================================================
# 4 & 6. Chia theo nhóm rating và tách comment_id độc lập
# =========================================================
low_rating_ids = df[df["rating"] <= 2]["comment_id"].unique()
high_rating_ids = df[df["rating"] >= 4]["comment_id"].unique()

def create_transaction_by_ids(ids):
    subset = df[df["comment_id"].isin(ids)]
    transactions = subset.groupby("comment_id")["item"].apply(list).tolist()
    return transactions

# =========================================================
# 7. Tạo danh sách giỏ hàng (transactions) cho từng nhóm
# =========================================================
low_transactions = create_transaction_by_ids(low_rating_ids)
high_transactions = create_transaction_by_ids(high_rating_ids)

# =========================================================
# 8 & 9. Chạy Apriori & Sinh Association Rules (min_sup=0.05, min_conf=0.6)
# =========================================================
low_rules = run_apriori_and_rules(low_transactions, min_support=0.05, min_confidence=0.6)
high_rules = run_apriori_and_rules(high_transactions, min_support=0.05, min_confidence=0.6)

# =========================================================
# 10. Thêm nhãn nhóm rating
# =========================================================
if not low_rules.empty:
    low_rules["rating_group"] = "LOW"
if not high_rules.empty:
    high_rules["rating_group"] = "HIGH"

# =========================================================
# 11. Gộp các luật từ hai nhóm
# =========================================================
all_rules = pd.concat([low_rules, high_rules], ignore_index=True)

# =========================================================
# 12. Chuyển đổi định dạng frozenset sang chuỗi string văn bản
# =========================================================
if not all_rules.empty:
    all_rules["antecedents"] = all_rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    all_rules["consequents"] = all_rules["consequents"].apply(lambda x: ", ".join(list(x)))

# =========================================================
# 13. Lưu kết quả ra file định dạng CSV
# =========================================================
all_rules.to_csv("apriori_rules.csv", index=False, encoding="utf-8-sig")
print("Đã thực thi thành công và lưu file kết quả: apriori_rules.csv")