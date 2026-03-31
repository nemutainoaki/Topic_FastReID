import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sys
import os
import itertools
import time
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# 設定 FastReID 路徑
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor

# ===========================
# ⚙️ 設定區 (互相比對 + 遮蔽車牌版)
# ===========================
INPUT_FOLDER = '../database_fake'        # 您的圖片資料夾
OUTPUT_ROOT = 'output_reid_result_all_masked'   # 結果輸出位置

# YOLO 模型路徑
YOLO_MODEL_PATH = '../best.pt'           # 裁切車頭用
YOLO_PLATE_MODEL_PATH = '../plate.pt'    # 遮蔽車牌用

# FastReID 設定
MODEL_WEIGHTS = "model_best.pth"         
CONFIG_FILE = "configs/VeRi/sbs_R50-ibn.yml" 

# 定義 10 個區間的名稱 (0-10, 10-20, ..., 90-100)
INTERVAL_FOLDERS = [f"{i}-{i+10}" for i in range(0, 100, 10)]
# ===========================

def setup_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(CONFIG_FILE)
    cfg.MODEL.WEIGHTS = MODEL_WEIGHTS
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.freeze()
    return cfg

def get_preprocess_transform():
    normalize_transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    preprocess = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        normalize_transform
    ])
    return preprocess

def preprocess_image(img_bgr, transform):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil)
    img_tensor = img_tensor.unsqueeze(0) 
    return img_tensor

def crop_car_from_image(model_car, img_bgr_full):
    """YOLO 自動裁切車頭，並在外圍畫上紅色 Bounding Box"""
    if img_bgr_full is None: return None
    results = model_car(img_bgr_full, conf=0.8, save=False, verbose=False)
    
    if len(results[0].boxes.xyxy) > 0:
        box = results[0].boxes.xyxy[0]
        x1, y1, x2, y2 = map(int, box) 
        
        # 裁切出車體
        cropped_car = img_bgr_full[y1:y2, x1:x2].copy() # 加上 copy() 避免改動原圖
        
        # --- 新增：畫紅線 ---
        # 取得裁切後的寬高
        h, w = cropped_car.shape[:2]
        # 在裁切圖的邊緣畫紅色矩形 (B, G, R) = (0, 0, 255)，線條粗細設為 4
        cv2.rectangle(cropped_car, (0, 0), (w-1, h-1), (0, 0, 255), 4)
        # --------------------
        
        return cropped_car
    return None

def mask_plate_from_image(model_plate, img_bgr_cropped):
    """在裁切後的車頭圖片中找到車牌並塗黑"""
    if img_bgr_cropped is None: return None
    img_copy = img_bgr_cropped.copy()
    
    # 信心度可調低 (例如 0.5)，因為範圍已經縮小到車頭了
    results = model_plate(source=img_copy, conf=0.5, save=False, verbose=False)
    
    for res in results:
        for box in res.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            # 畫黑色實心矩形完全遮蔽車牌
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 0), -1)
            
    return img_copy

def main():
    # 0. 動態建立 10 個區間資料夾
    for d in INTERVAL_FOLDERS:
        os.makedirs(os.path.join(OUTPUT_ROOT, d), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用裝置: {device}")

    # 1. 載入模型
    print("--- 正在載入模型 ---")
    try:
        yolo_model = YOLO(YOLO_MODEL_PATH)
        plate_model = YOLO(YOLO_PLATE_MODEL_PATH) # 載入車牌遮蔽模型
        
        cfg = setup_cfg()
        predictor = DefaultPredictor(cfg)
        reid_model = predictor.model
        reid_model.eval()
        print("✅ 模型載入成功！")
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}")
        sys.exit()

    transform = get_preprocess_transform()

    # 2. 掃描圖片並提取特徵 (Feature Cache)
    valid_exts = {'.png', '.jpg', '.jpeg'}
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ 找不到輸入資料夾: {INPUT_FOLDER}")
        sys.exit()

    files = [f for f in os.listdir(INPUT_FOLDER) if os.path.splitext(f)[1].lower() in valid_exts]
    files.sort()
    
    print(f"\n--- 階段一：預處理、畫紅框、遮蔽車牌與提取特徵 (共 {len(files)} 張) ---")
    data_cache = {} 
    
    for i, fname in enumerate(files):
        path = os.path.join(INPUT_FOLDER, fname)
        img_full = cv2.imread(path)
        if img_full is None: continue
        
        # 步驟 A: 裁切車頭 (現在會自帶紅框)
        crop_img = crop_car_from_image(yolo_model, img_full)
        
        if crop_img is not None:
            # 步驟 B: 塗黑車牌 (強制解耦特徵)
            masked_img = mask_plate_from_image(plate_model, crop_img)
            
            # 若沒找到車牌，退回使用原本的裁切圖
            final_img = masked_img if masked_img is not None else crop_img
            
            # 步驟 C: Re-ID 提取特徵
            tensor_img = preprocess_image(final_img, transform).to(device)
            with torch.no_grad():
                feat = reid_model(tensor_img).cpu() # 存回 CPU 節省顯存
            
            # 將「處理後的圖」與「特徵」存入快取
            data_cache[fname] = {
                'img': final_img, 
                'feat': feat
            }
            print(f"[{i+1}/{len(files)}] 已裁切畫框並遮蔽: {fname}")
        else:
            print(f"[{i+1}/{len(files)}] ⚠️ 略過 (未偵測到車頭): {fname}")

    # 3. 兩兩比對 (排列組合)
    pairs = list(itertools.combinations(data_cache.keys(), 2))
    total_pairs = len(pairs)
    print(f"\n--- 階段二：排列組合兩兩比對 (共 {total_pairs} 組) ---")
    
    report_data = []
    interval_counts = {folder: 0 for folder in INTERVAL_FOLDERS}
    start_time = time.time()

    for idx, (name1, name2) in enumerate(pairs):
        d1 = data_cache[name1]
        d2 = data_cache[name2]
        
        # 計算分數並轉換為 0 ~ 100 之間
        score_val = F.cosine_similarity(d1['feat'], d2['feat']).item()
        score_pct = max(0.0, min(100.0, score_val * 100))
        
        # 計算落在哪個區間
        lower_bound = min(90, int(score_pct // 10) * 10)
        target_folder = f"{lower_bound}-{lower_bound+10}"
        
        # 更新計數器
        interval_counts[target_folder] += 1
            
        # 產生比對圖 (使用已畫紅線並遮蔽車牌的影像)
        h1, w1 = d1['img'].shape[:2]
        h2, w2 = d2['img'].shape[:2]
        vis_h = max(h1, h2)
        vis_w = w1 + w2
        vis_img = np.zeros((vis_h, vis_w, 3), dtype=np.uint8)
        vis_img[:h1, :w1] = d1['img']
        vis_img[:h2, w1:w1+w2] = d2['img']
        
        # 畫分數
        text_color = (0, 255, 0) if score_pct >= 70 else (0, 0, 255)
        cv2.putText(vis_img, f"Score: {score_pct:.2f}%", (20, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 3)
        
        # 存檔
        n1 = os.path.splitext(name1)[0]
        n2 = os.path.splitext(name2)[0]
        save_name = f"{n1}_{n2}_masked.jpg"
        save_path = os.path.join(OUTPUT_ROOT, target_folder, save_name)
        cv2.imwrite(save_path, vis_img)
        
        # 紀錄
        report_data.append({'pair': f"{n1} vs {n2}", 'score': score_pct})
        
        if (idx + 1) % 100 == 0:
            print(f"進度: {idx+1}/{total_pairs}")

    # 4. 輸出統計與報告
    print("\n--- 正在產生統計報告 ---")
    report_data.sort(key=lambda x: x['score']) # 詳細報告由低至高排序

    report_path = os.path.join(OUTPUT_ROOT, "fastreid_masked_combinations_summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        # 區間統計摘要
        f.write("=== 評分區間統計摘要 (全組合+遮蔽車牌) ===\n")
        f.write(f"總比對數量: {total_pairs} 組\n")
        f.write("-" * 35 + "\n")
        for folder in INTERVAL_FOLDERS:
            count = interval_counts[folder]
            percentage = (count / total_pairs) * 100 if total_pairs > 0 else 0
            f.write(f"區間 {folder:>6}% : {count:>5} 組 ({percentage:>5.1f}%)\n")
        f.write("=" * 45 + "\n\n")
        
        # 詳細比對分數
        f.write("=== 詳細比對分數列表 (由低至高) ===\n")
        f.write(f"{'Pair':<30} | {'Score':<10}\n")
        f.write("-" * 45 + "\n")
        for item in report_data:
            line = f"{item['pair']:<30} | {item['score']:.2f}%\n"
            f.write(line)

    elapsed = time.time() - start_time
    print(f"🎉 全部完成！共比對 {total_pairs} 組，耗時: {elapsed:.2f} 秒")
    print(f"📁 結果與統計報告已儲存至: {OUTPUT_ROOT}/fastreid_masked_combinations_summary.txt")

if __name__ == "__main__":
    main()