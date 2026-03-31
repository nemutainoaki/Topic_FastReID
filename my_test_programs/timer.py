import cv2
import torch
import os
import sys
import time
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# ==========================================
# ⚙️ 設定區
# ==========================================
INPUT_FOLDER = 'database_fake'            # 要測試的圖片資料夾
YOLO_CAR_MODEL = 'best.pt'      # YOLO 車輛偵測模型

# FastReID 設定
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor
MODEL_WEIGHTS = "model_best.pth"
CONFIG_FILE = "configs/VeRi/sbs_R50-ibn.yml"
# ==========================================

def setup_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(CONFIG_FILE)
    cfg.MODEL.WEIGHTS = MODEL_WEIGHTS
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.freeze()
    return cfg

def get_preprocess_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def preprocess_image(img_bgr, transform, device):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    return transform(img_pil).unsqueeze(0).to(device)

def crop_car_from_image(model_car, img_bgr_full):
    if img_bgr_full is None: return None
    results = model_car(img_bgr_full, conf=0.8, save=False, verbose=False)
    if len(results[0].boxes.xyxy) > 0:
        x1, y1, x2, y2 = map(int, results[0].boxes.xyxy[0]) 
        return img_bgr_full[y1:y2, x1:x2].copy()
    return None

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 啟動 FastReID 測速程式 (Using {device})")

    # 1. 載入模型
    print("--- 載入模型中 ---")
    try:
        yolo_car = YOLO(YOLO_CAR_MODEL)
        cfg = setup_cfg()
        reid_model = DefaultPredictor(cfg).model
        reid_model.eval()
    except Exception as e:
        print(f"模型載入失敗: {e}")
        sys.exit()
        
    transform = get_preprocess_transform()

    # 取得圖片列表
    valid_exts = {'.png', '.jpg', '.jpeg'}
    files = sorted([f for f in os.listdir(INPUT_FOLDER) if os.path.splitext(f)[1].lower() in valid_exts])
    total_files = len(files)
    
    if total_files == 0:
        print(f"❌ 錯誤: 在 {INPUT_FOLDER} 中找不到圖片。")
        sys.exit()

    print(f"\n--- 準備測試 {total_files} 張圖片 ---")

    # 2. 模型暖機 (Warm-up)
    # 建立一個假的隨機張量讓模型先跑幾次，喚醒 GPU
    print("🔥 正在進行 GPU 暖機 (Warm-up)...")
    dummy_tensor = torch.randn(1, 3, 256, 256).to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = reid_model(dummy_tensor)
    if device == "cuda":
        torch.cuda.synchronize()
    print("✅ 暖機完成！開始正式測速。")

    # 3. 正式測速迴圈
    fastreid_times = []
    success_count = 0

    for i, fname in enumerate(files):
        path = os.path.join(INPUT_FOLDER, fname)
        img_full = cv2.imread(path)
        if img_full is None: continue
        
        # YOLO 裁切 (這部分的時間我們不計入 FastReID 測速)
        crop_img = crop_car_from_image(yolo_car, img_full)
        if crop_img is None:
            continue
            
        # 前處理 (轉換成 Tensor 並移至 GPU)
        tensor_img = preprocess_image(crop_img, transform, device)
        
        # --- ⏱️ 開始計時 (精準計算推論時間) ---
        if device == "cuda":
            torch.cuda.synchronize() # 確保前面的動作都做完了
        
        t_start = time.time()
        
        with torch.no_grad():
            feat = reid_model(tensor_img)
            
        if device == "cuda":
            torch.cuda.synchronize() # 確保特徵真的算完了
            
        t_end = time.time()
        # --- ⏱️ 結束計時 ---
        
        duration_ms = (t_end - t_start) * 1000
        fastreid_times.append(duration_ms)
        success_count += 1
        
        print(f"[{i+1}/{total_files}] {fname} | FastReID 耗時: {duration_ms:.2f} ms", end="\r")

    # 4. 輸出統計報告
    if len(fastreid_times) > 0:
        avg_time = sum(fastreid_times) / len(fastreid_times)
        min_time = min(fastreid_times)
        max_time = max(fastreid_times)
        
        print("\n\n" + "="*50)
        print("       ⚡ FastReID 效能測速報告 ⚡       ")
        print("="*50)
        print(f"成功處理張數: {success_count} 張")
        print("-" * 50)
        print(f"⏱️ 平均耗時 (Average) : {avg_time:.2f} ms")
        print(f"⏱️ 最快耗時 (Min)     : {min_time:.2f} ms")
        print(f"⏱️ 最慢耗時 (Max)     : {max_time:.2f} ms")
        print("="*50)
        print("💡 註: 此時間僅包含神經網路前向傳播 (Forward Pass) 時間，不含 YOLO 裁切與圖片讀取。")
    else:
        print("\n❌ 沒有成功萃取到任何特徵，請檢查 YOLO 是否有切到車子。")

if __name__ == "__main__":
    main()