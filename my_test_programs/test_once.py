import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sys
import os
print("🔍 Python 認為的絕對路徑：", os.path.abspath('../img0/048.JPG'))
print("📁 檔案真的存在嗎？", os.path.exists('../img0/048.JPG'))
import time
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# 設定 FastReID 路徑
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor

# ===========================
# ⚙️ 設定區 (請指定要比對的兩張圖)
# ===========================
IMAGE_PATH_1 = '../database_fake/051.png'  # 提供車牌的車 (圖1)
IMAGE_PATH_2 = '../database_fake/090.JPG'  # 被換車牌的車 (圖2)

OUTPUT_RESULT = 'abc.jpg'   # 結果輸出檔名

YOLO_CAR_MODEL = '../best.pt'        # 裁切車頭用
YOLO_PLATE_MODEL = '../plate.pt'           # 找車牌用

MODEL_WEIGHTS = "model_best.pth"           # FastReID 權重
CONFIG_FILE = "configs/VeRi/sbs_R50-ibn.yml"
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
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def preprocess_image(img_bgr, transform, device):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    return img_tensor

def crop_car_from_image(model_car, img_bgr_full):
    """裁切車輛"""
    if img_bgr_full is None: return None
    results = model_car(img_bgr_full, conf=0.8, save=False, verbose=False)
    if len(results[0].boxes.xyxy) > 0:
        x1, y1, x2, y2 = map(int, results[0].boxes.xyxy[0]) 
        return img_bgr_full[y1:y2, x1:x2].copy()
    return None

def swap_license_plate(car_img1, car_img2, plate_model):
    """將 car_img1 的車牌 P 到 car_img2 上"""
    res1 = plate_model(car_img1, conf=0.5, save=False, verbose=False)
    res2 = plate_model(car_img2, conf=0.5, save=False, verbose=False)
    
    if len(res1[0].boxes) == 0:
        print("⚠️ 警告: 圖 1 找不到車牌，無法複製！")
        return car_img2.copy()
    if len(res2[0].boxes) == 0:
        print("⚠️ 警告: 圖 2 找不到車牌位置，無法貼上！")
        return car_img2.copy()

    # 取得圖1車牌座標並裁切 (複製)
    p1_x1, p1_y1, p1_x2, p1_y2 = map(int, res1[0].boxes.xyxy[0])
    plate_img = car_img1[p1_y1:p1_y2, p1_x1:p1_x2]
    
    # 取得圖2車牌座標 (準備貼上的目標位置)
    p2_x1, p2_y1, p2_x2, p2_y2 = map(int, res2[0].boxes.xyxy[0])
    target_w = p2_x2 - p2_x1
    target_h = p2_y2 - p2_y1
    
    # 將圖1車牌縮放到符合圖2車牌的大小
    plate_resized = cv2.resize(plate_img, (target_w, target_h))
    
    # 執行覆蓋 (P圖)
    car2_modified = car_img2.copy()
    car2_modified[p2_y1:p2_y2, p2_x1:p2_x2] = plate_resized
    
    print("✅ 成功將 圖1 的車牌移植到 圖2 上！")
    return car2_modified

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- 啟動 P圖測試模式 (使用 {device}) ---")

    # 1. 載入模型
    try:
        yolo_car = YOLO(YOLO_CAR_MODEL)
        yolo_plate = YOLO(YOLO_PLATE_MODEL)
        cfg = setup_cfg()
        reid_model = DefaultPredictor(cfg).model
        reid_model.eval()
    except Exception as e:
        print(f"模型載入失敗: {e}")
        sys.exit()

    transform = get_preprocess_transform()

    # 2. 讀取圖片並裁切車輛
    img1 = cv2.imread(IMAGE_PATH_1)
    img2 = cv2.imread(IMAGE_PATH_2)
    
    if img1 is None or img2 is None:
        print("❌ 找不到圖片，請檢查路徑設定。")
        sys.exit()

    car1 = crop_car_from_image(yolo_car, img1)
    car2 = crop_car_from_image(yolo_car, img2)

    if car1 is None or car2 is None:
        print("❌ 無法偵測到車輛。")
        sys.exit()

    # 3. 執行 P 圖 (換車牌)
    print("正在進行車牌移植...")
    car2_fake = swap_license_plate(car1, car2, yolo_plate)

    # 4. FastReID 提取特徵並計算分數
    print("正在計算 FastReID 相似度...")
    t_car1 = preprocess_image(car1, transform, device)
    t_car2_fake = preprocess_image(car2_fake, transform, device)

    with torch.no_grad():
        feat1 = reid_model(t_car1)
        feat2 = reid_model(t_car2_fake)
        score_val = F.cosine_similarity(feat1, feat2).item()
        score_pct = max(0.0, min(100.0, score_val * 100))

    print(f"\n🎯 最終相似度: {score_pct:.2f}%")

# 5. 視覺化結果 (並排顯示)
    h1, w1 = car1.shape[:2]
    
    # 將 car2_fake 強制縮放成跟 car1 一模一樣的長寬
    car2_fake_resized = cv2.resize(car2_fake, (w1, h1))
    
    # 使用 np.hstack 直接水平合併兩張圖片 (不需要再建立空白畫布)
    vis_img = np.hstack((car1, car2_fake_resized))
    
    # 畫出分數與說明
    text_color = (0, 255, 0) if score_pct >= 70 else (0, 0, 255)
    cv2.putText(vis_img, f"Score: {score_pct:.2f}%", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)
    cv2.putText(vis_img, "Image 1 (Source)", (20, h1 - 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    # 注意右邊文字的 X 座標起點為 w1 + 20
    cv2.putText(vis_img, "Image 2 (Fake Plate)", (w1 + 20, h1 - 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.imwrite(OUTPUT_RESULT, vis_img)
    print(f"📁 比較圖已儲存為: {OUTPUT_RESULT}")
    
    # 自動彈出視窗顯示結果 (可選)
    cv2.imshow("Fake Plate Test", vis_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()