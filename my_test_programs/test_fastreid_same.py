import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sys
import os
import time
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# 設定 FastReID 路徑
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor

# ===========================
# ⚙️ 設定區 (一對一比對版)
# ===========================
# 1. 輸入雙資料夾 (確保兩邊的對應圖片檔名相同，如 001.jpg)
FOLDER_A = '../img0'   # 資料夾 A (例如: 真車圖庫)
FOLDER_B = '../img1'   # 資料夾 B (例如: AB車圖庫)
OUTPUT_ROOT = 'output_1vs1_result' # 結果輸出位置

# 2. 模型路徑
YOLO_MODEL_PATH = '../best.pt' 
MODEL_WEIGHTS = "model_best.pth"           
CONFIG_FILE = "configs/VeRi/sbs_R50-ibn.yml" 

# 3. 定義 10 個區間的名稱 (0-10, 10-20, ..., 90-100)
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
    if img_bgr_full is None: return None
    results = model_car(img_bgr_full, conf=0.8, save=False, verbose=False)
    
    if len(results[0].boxes.xyxy) > 0:
        box = results[0].boxes.xyxy[0]
        x1, y1, x2, y2 = map(int, box) 
        cropped_car = img_bgr_full[y1:y2, x1:x2]
        return cropped_car
    return None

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
        cfg = setup_cfg()
        predictor = DefaultPredictor(cfg)
        reid_model = predictor.model
        reid_model.eval()
        print("✅ 模型載入成功！")
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}")
        sys.exit()

    transform = get_preprocess_transform()

    # 2. 確認資料夾與檔案
    if not os.path.exists(FOLDER_A) or not os.path.exists(FOLDER_B):
        print(f"❌ 找不到指定的資料夾，請檢查 FOLDER_A 或 FOLDER_B 路徑。")
        sys.exit()

    valid_exts = {'.png', '.jpg', '.jpeg'}
    files_A = [f for f in os.listdir(FOLDER_A) if os.path.splitext(f)[1].lower() in valid_exts]
    files_A.sort()
    
    print(f"\n--- 開始 1對1 比對 (發現 {len(files_A)} 個潛在檔案) ---")
    
    report_data = []
    interval_counts = {folder: 0 for folder in INTERVAL_FOLDERS}
    valid_pairs = 0
    start_time = time.time()

    for idx, fname in enumerate(files_A):
        path_A = os.path.join(FOLDER_A, fname)
        
        # --- 修改區塊：只取主檔名，動態配對 B 資料夾的副檔名 ---
        name_no_ext = os.path.splitext(fname)[0] # 取得檔名 (例如 "001")
        path_B = None
        
        # 讓程式自動嘗試各種常見的圖片副檔名
        possible_exts = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        for ext in possible_exts:
            temp_path = os.path.join(FOLDER_B, name_no_ext + ext)
            if os.path.exists(temp_path):
                path_B = temp_path
                break # 一旦找到確實存在的檔案，就鎖定路徑並跳出尋找
                
        if path_B is None:
            print(f"[{idx+1}/{len(files_A)}] ⚠️ 略過: 在資料夾 B 中找不到對應檔案 ({name_no_ext})")
            continue
        # ------------------------------------------------------
            
        # 讀取圖片
        img_A = cv2.imread(path_A)
        img_B = cv2.imread(path_B)
        
        # YOLO 裁切車頭
        crop_A = crop_car_from_image(yolo_model, img_A)
        crop_B = crop_car_from_image(yolo_model, img_B)
        
        if crop_A is None or crop_B is None:
            print(f"[{idx+1}/{len(files_A)}] ⚠️ 略過: 圖片 A 或 B 無法偵測到車頭 ({fname})")
            continue
            
        # Re-ID 提取特徵並計算分數
        t_A = preprocess_image(crop_A, transform).to(device)
        t_B = preprocess_image(crop_B, transform).to(device)
        
        with torch.no_grad():
            feat_A = reid_model(t_A)
            feat_B = reid_model(t_B)
            score_val = F.cosine_similarity(feat_A, feat_B).item()
            
        score_pct = max(0.0, min(100.0, score_val * 100))
        
        # 分區間存放 (0-10, 10-20...)
        lower_bound = min(90, int(score_pct // 10) * 10)
        target_folder = f"{lower_bound}-{lower_bound+10}"
        interval_counts[target_folder] += 1
        
        # 產生並排比對圖
        h1, w1 = crop_A.shape[:2]
        h2, w2 = crop_B.shape[:2]
        vis_h = max(h1, h2)
        vis_w = w1 + w2
        vis_img = np.zeros((vis_h, vis_w, 3), dtype=np.uint8)
        vis_img[:h1, :w1] = crop_A
        vis_img[:h2, w1:w1+w2] = crop_B
        
        # 畫分數
        text_color = (0, 255, 0) if score_pct >= 70 else (0, 0, 255)
        cv2.putText(vis_img, f"Score: {score_pct:.2f}%", (20, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 3)
        
        # 存檔
        name_no_ext = os.path.splitext(fname)[0]
        save_name = f"{name_no_ext}_1vs1.jpg"
        save_path = os.path.join(OUTPUT_ROOT, target_folder, save_name)
        cv2.imwrite(save_path, vis_img)
        
        # 紀錄清單
        report_data.append({'pair': fname, 'score': score_pct})
        valid_pairs += 1
        
        print(f"[{idx+1}/{len(files_A)}] ✅ 完成比對: {fname} -> {score_pct:.2f}%")

    # 4. 輸出統計與報告
    print("\n--- 正在產生統計報告 ---")
    report_data.sort(key=lambda x: x['score']) # 詳細報告由低到高排序

    report_path = os.path.join(OUTPUT_ROOT, "1vs1_summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        # 第一部分：寫入區間統計摘要
        f.write("=== 1對1 評分區間統計摘要 ===\n")
        f.write(f"成功比對數量: {valid_pairs} 組\n")
        f.write("-" * 30 + "\n")
        for folder in INTERVAL_FOLDERS:
            count = interval_counts[folder]
            percentage = (count / valid_pairs) * 100 if valid_pairs > 0 else 0
            f.write(f"區間 {folder:>6}% : {count:>5} 組 ({percentage:>5.1f}%)\n")
        f.write("=" * 45 + "\n\n")
        
        # 第二部分：寫入詳細比對分數
        f.write("=== 詳細比對分數列表 (由低至高) ===\n")
        f.write(f"{'Filename':<30} | {'Score':<10}\n")
        f.write("-" * 45 + "\n")
        for item in report_data:
            line = f"{item['pair']:<30} | {item['score']:.2f}%\n"
            f.write(line)

    elapsed = time.time() - start_time
    print(f"🎉 全部完成！共比對 {valid_pairs} 組，耗時: {elapsed:.2f} 秒")
    print(f"📁 結果與統計報告已儲存至: {OUTPUT_ROOT}/1vs1_summary.txt")

if __name__ == "__main__":
    main()