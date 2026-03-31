import sys
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# 設定 FastReID 路徑
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor

# ==========================================
# ⚙️ 設定區 (請修改這裡)
# ==========================================
# 1. 指定要比對的兩張圖片路徑
IMG1_PATH = '../img0/051.JPG'  # 請換成您的圖片路徑
IMG2_PATH = '../img1/051.JPG'  # 請換成您的圖片路徑

# 2. YOLO 模型路徑
MODEL_CAR_PATH = '../best.pt'   # 車頭偵測模型
MODEL_PLATE_PATH = '../plate.pt'      # 車牌偵測模型

# 3. FastReID 設定 (VeRi-776)
REID_WEIGHTS = "model_best.pth"
REID_CONFIG = "configs/VeRi/sbs_R50-ibn.yml"

# 4. 判定門檻
THRESHOLD = 70.0 
# ==========================================

def setup_fastreid():
    """初始化 FastReID 模型"""
    cfg = get_cfg()
    cfg.merge_from_file(REID_CONFIG)
    cfg.MODEL.WEIGHTS = REID_WEIGHTS
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.freeze()
    predictor = DefaultPredictor(cfg)
    return predictor.model

def get_preprocess_transform():
    """影像前處理: Resize -> Tensor -> Normalize"""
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
    """OpenCV BGR 轉 PyTorch Tensor"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil)
    img_tensor = img_tensor.unsqueeze(0) # 加 batch 維度
    return img_tensor

def crop_car_from_image(model_car, img_bgr_full):
    """YOLO 裁切車頭"""
    if img_bgr_full is None: return None
    results = model_car(img_bgr_full, conf=0.6, save=False, verbose=False)
    
    if len(results[0].boxes.xyxy) > 0:
        # 找最大的車子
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
    else:
        print("⚠️ 警告: 未偵測到車頭，使用原圖")
        return img_bgr_full

def mask_plate_from_image(model_plate, img_bgr_cropped):
    """YOLO 遮蔽車牌 (塗黑)"""
    if img_bgr_cropped is None: return None
    img_copy = img_bgr_cropped.copy()
    # 偵測車牌
    results = model_plate(source=img_copy, conf=0.5, save=False, verbose=False)
    
    masked_count = 0
    for res in results:
        for box in res.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            # 畫黑色實心矩形
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 0), -1)
            masked_count += 1
            
    if masked_count > 0:
        print(f"  -> 已遮蔽 {masked_count} 個車牌區域")
    else:
        print(f"  -> 未偵測到車牌 (無需遮蔽)")
        
    return img_copy

def main():
    print(f"=== FastReID 單次比對系統 (含車牌遮蔽) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用裝置: {device}")

    # 1. 載入圖片
    if not os.path.exists(IMG1_PATH) or not os.path.exists(IMG2_PATH):
        print("❌ 錯誤：找不到圖片路徑，請檢查設定。")
        return

    img1 = cv2.imread(IMG1_PATH)
    img2 = cv2.imread(IMG2_PATH)
    
    if img1 is None or img2 is None:
        print("❌ 錯誤：圖片讀取失敗 (檔案可能損毀)。")
        return

    # 2. 載入模型
    print("正在載入模型...")
    try:
        yolo_car = YOLO(MODEL_CAR_PATH)
        yolo_plate = YOLO(MODEL_PLATE_PATH)
        reid_model = setup_fastreid()
        reid_model.eval()
        transform = get_preprocess_transform()
        print("✅ 模型載入完成！")
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}")
        return

    # 3. 處理圖片 (裁切 -> 遮牌)
    print("\n[圖片 1 處理中...]")
    final1 = crop_car_from_image(yolo_car, img1)

    print("\n[圖片 2 處理中...]")
    final2 = crop_car_from_image(yolo_car, img2)

    # 4. 提取特徵 & 比對
    print("\n計算相似度中...")
    t1 = preprocess_image(final1, transform).to(device)
    t2 = preprocess_image(final2, transform).to(device)

    with torch.no_grad():
        feat1 = reid_model(t1)
        feat2 = reid_model(t2)
        similarity = F.cosine_similarity(feat1, feat2).item()
        score_pct = max(0, similarity) * 100

    # 5. 顯示結果
    print("-" * 30)
    print(f"🏆 相似度分數: {score_pct:.2f}%")
    
    status = "SAME CAR (Pass)" if score_pct >= THRESHOLD else "DIFFERENT (Fail)"
    color = (0, 255, 0) if score_pct >= THRESHOLD else (0, 0, 255)
    print(f"判定結果: {status}")
    print("-" * 30)

    # 6. 視覺化 (並排顯示)
    h1, w1 = final1.shape[:2]
    h2, w2 = final2.shape[:2]
    
    # 統一高度
    target_h = max(h1, h2)
    def resize_to_h(img, h):
        r = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1]*r), h))

    vis1 = resize_to_h(final1, target_h)
    vis2 = resize_to_h(final2, target_h)
    vis_img = np.hstack((vis1, vis2))

    # 加上分數文字
    cv2.putText(vis_img, f"Score: {score_pct:.2f}%", (20, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
    cv2.putText(vis_img, status, (20, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
    cv2.imshow("Result", vis_img)
    print("按任意鍵關閉視窗...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()