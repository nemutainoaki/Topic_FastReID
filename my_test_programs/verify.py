import sys
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# 設定 FastReID 路徑 (確保能 import)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor

# ==========================================
# ⚙️ 設定區
# ==========================================
# 1. 來源與輸出
SOURCE_FOLDER = '../55-100'   # 讀取這裡的檔名 (例如 001_002.jpg)
DATABASE_FOLDER = '../database'              # 原始圖片資料庫
OUTPUT_FOLDER = 'output_fastreid_55-100'  # 結果存到這裡

# 2. YOLO 模型路徑
MODEL_CAR_PATH = '../best.pt'
MODEL_PLATE_PATH = '../plate.pt'

# 3. FastReID 設定 (使用 VeRi-776 模型)
# 請確認這兩個檔案都在 fast-reid 根目錄下
REID_WEIGHTS = "model_best.pth"
REID_CONFIG = "configs/VeRi/sbs_R50-ibn.yml"

# 4. 判定門檻 (僅用於文字顯示顏色，不影響排序)
THRESHOLD = 70.0 

# ==========================================
# FastReID 準備函式
# ==========================================

def setup_fastreid():
    cfg = get_cfg()
    cfg.merge_from_file(REID_CONFIG)
    cfg.MODEL.WEIGHTS = REID_WEIGHTS
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.freeze()
    return DefaultPredictor(cfg)

def get_preprocess_transform():
    """建立圖片前處理 (轉 Tensor + 正規化)"""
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
    """OpenCV BGR -> PyTorch Tensor"""
    # 轉 RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil)
    img_tensor = img_tensor.unsqueeze(0) # 增加 Batch 維度
    return img_tensor

# ==========================================
# 影像處理函式 (YOLO & 遮牌)
# ==========================================

def crop_car_from_image(model_car, img_bgr_full):
    """裁切車頭"""
    if img_bgr_full is None: return None
    # FastReID 抗光影強，不需要 HSV 調整，直接丟原圖即可
    results = model_car(img_bgr_full, conf=0.6, save=False, verbose=False)
    
    if len(results[0].boxes.xyxy) > 0:
        # 找面積最大的物件
        best_box = None
        max_area = 0
        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                best_box = (x1, y1, x2, y2)
        
        x1, y1, x2, y2 = best_box
        cropped_car = img_bgr_full[y1:y2, x1:x2]
        return cropped_car
    return None

def mask_plate_from_image(model_plate, img_bgr_cropped):
    """遮蔽車牌 (塗黑)"""
    if img_bgr_cropped is None: return None
    img_copy = img_bgr_cropped.copy()
    results = model_plate(source=img_copy, conf=0.5, save=False, verbose=False)
    
    for res in results:
        for box in res.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            # 畫黑色實心矩形遮蔽
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 0), -1)
            
    return img_copy

def find_image_in_database(name_no_ext, db_folder):
    """在資料庫中尋找檔案"""
    # 支援常見副檔名
    for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
        path = os.path.join(db_folder, name_no_ext + ext)
        if os.path.exists(path):
            return cv2.imread(path)
    
    # 模糊搜尋 (如果檔名包含字串)
    import glob
    files = glob.glob(os.path.join(db_folder, f"*{name_no_ext}*"))
    for f in files:
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            return cv2.imread(f)
            
    return None

# ==========================================
# 主程式
# ==========================================

if __name__ == '__main__':
    
    # 建立輸出資料夾
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # 檢查來源資料夾
    if not os.path.exists(SOURCE_FOLDER):
        print(f"錯誤：找不到來源資料夾 {SOURCE_FOLDER}")
        sys.exit()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用裝置: {device}")

    # 1. 載入模型
    print("--- 正在載入模型... ---")
    try:
        # YOLO
        model_car = YOLO(MODEL_CAR_PATH)
        plate_model = YOLO(MODEL_PLATE_PATH)
        
        # FastReID
        predictor = setup_fastreid()
        reid_model = predictor.model
        reid_model.eval() # 設定為評估模式
        transform = get_preprocess_transform()
        
        print("✅ 所有模型載入成功！")
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}")
        print("請確認路徑與設定檔是否正確。")
        sys.exit()

    # 2. 取得檔案列表
    file_list = [f for f in os.listdir(SOURCE_FOLDER) if f.lower().endswith(('.jpg', '.png'))]
    print(f"--- 找到 {len(file_list)} 組配對任務 ---")

    report_data = [] # 格式: {'pair': '001 vs 002', 'score': 85.5}

    for idx, filename in enumerate(file_list):
        # 解析檔名 "040_041.jpg" -> "040", "041"
        name_no_ext = os.path.splitext(filename)[0]
        try:
            if '_' in name_no_ext:
                parts = name_no_ext.split('_')
                # 取前兩個當作 ID (處理像 001_002_result.jpg 這種狀況)
                name1, name2 = parts[0], parts[1]
            else:
                print(f"跳過格式不符的檔名: {filename}")
                continue
        except ValueError:
            print(f"跳過無法解析的檔名: {filename}")
            continue

        print(f"[{idx+1}/{len(file_list)}] 正在處理: {name1} vs {name2}")

        # 讀取圖片
        img1 = find_image_in_database(name1, DATABASE_FOLDER)
        img2 = find_image_in_database(name2, DATABASE_FOLDER)

        if img1 is None or img2 is None:
            print(f"  ❌ 找不到原始圖片，跳過。")
            continue

        # YOLO 裁切 & 遮牌
        crop1 = crop_car_from_image(model_car, img1)
        crop2 = crop_car_from_image(model_car, img2)

        if crop1 is None or crop2 is None:
            print(f"  ⚠️ 無法偵測車頭，嘗試使用原圖...")
            crop1 = crop1 if crop1 is not None else img1
            crop2 = crop2 if crop2 is not None else img2

        # 遮蔽車牌 (為了讓 ReID 專注車身特徵)
        img1_ready = mask_plate_from_image(plate_model, crop1)
        img2_ready = mask_plate_from_image(plate_model, crop2)

        # FastReID 提取特徵
        t1 = preprocess_image(img1_ready, transform).to(device)
        t2 = preprocess_image(img2_ready, transform).to(device)

        with torch.no_grad():
            feat1 = reid_model(t1)
            feat2 = reid_model(t2)
            similarity = F.cosine_similarity(feat1, feat2).item()
            score_pct = max(0, similarity) * 100

        print(f"  -> 分數: {score_pct:.2f}%")

        # --- 視覺化與存檔 ---
        # 統一高度以便並排
        h1, w1 = img1_ready.shape[:2]
        h2, w2 = img2_ready.shape[:2]
        target_h = max(h1, h2)
        
        # 調整大小以符合高度
        def resize_to_h(img, h):
            r = h / img.shape[0]
            return cv2.resize(img, (int(img.shape[1]*r), h))

        vis1 = resize_to_h(img1_ready, target_h)
        vis2 = resize_to_h(img2_ready, target_h)
        
        # 左右拼接
        vis_img = np.hstack((vis1, vis2))

        # 寫上分數
        color = (0, 255, 0) if score_pct >= THRESHOLD else (0, 0, 255)
        text_status = "PASS" if score_pct >= THRESHOLD else "FAIL"
        
        cv2.putText(vis_img, f"Score: {score_pct:.2f}% ({text_status})", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(vis_img, f"{name1} vs {name2}", (20, target_h - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 存檔
        save_path = os.path.join(OUTPUT_FOLDER, filename)
        cv2.imwrite(save_path, vis_img)

        # 紀錄數據
        report_data.append({
            'pair': f"{name1} vs {name2}",
            'score': score_pct
        })

    # --- 輸出報告 ---
    print("\n--- 正在產生報告 (依分數由低到高排序) ---")
    report_data.sort(key=lambda x: x['score']) # 低 -> 高

    report_path = os.path.join(OUTPUT_FOLDER, "fastreid_results.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{'Pair':<20} | {'Score':<10}\n")
        f.write("-" * 35 + "\n")
        
        for item in report_data:
            line = f"{item['pair']:<20} | {item['score']:.2f}%\n"
            f.write(line)
            
    print(f"報告已儲存至: {report_path}")
    print("全部完成！")