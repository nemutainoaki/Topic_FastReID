import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sys
import os
from PIL import Image
from torchvision import transforms

# 設定 FastReID 路徑
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor

# ===========================
# 設定區
# ===========================
# 1. 圖片路徑
IMG_PATH_1 = '../database_1/001.png'
IMG_PATH_2 = '../database_1/002.png'

# 2. 權重檔
MODEL_WEIGHTS = "model_best.pth" 

# 3. 設定檔
CONFIG_FILE = "configs/VeRi/bagtricks_R50-ibn.yml" 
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
    """建立圖片前處理 (轉 Tensor + 正規化)"""
    # 這是 ImageNet 標準的正規化參數，Re-ID 模型通用
    normalize_transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    preprocess = transforms.Compose([
        transforms.Resize((256, 256)), # 強制縮放到模型輸入大小
        transforms.ToTensor(),         # 轉成 Tensor (0~1)
        normalize_transform            # 正規化
    ])
    return preprocess

def preprocess_image(img_bgr, transform):
    """將 OpenCV 圖片轉為模型可吃的 Tensor"""
    # 1. BGR 轉 RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # 2. 轉 PIL
    img_pil = Image.fromarray(img_rgb)
    # 3. 執行轉換
    img_tensor = transform(img_pil)
    # 4. 增加 Batch 維度 (3, H, W) -> (1, 3, H, W)
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor

def main():
    print(f"正在載入模型: {MODEL_WEIGHTS} ...")
    try:
        cfg = setup_cfg()
        predictor = DefaultPredictor(cfg)
        # 雖然叫 predictor，但在 FastReID 裡它是一個包含 model 的物件
        # 我們需要直接存取裡面的 model
        model = predictor.model
        model.eval()
    except Exception as e:
        print(f"模型載入失敗: {e}")
        return

    # 準備前處理工具
    transform = get_preprocess_transform()
    device = cfg.MODEL.DEVICE

    # 讀取圖片
    print(f"讀取圖片...")
    img1 = cv2.imread(IMG_PATH_1)
    img2 = cv2.imread(IMG_PATH_2)

    if img1 is None or img2 is None:
        print("錯誤：找不到圖片")
        return

    # 提取特徵
    print("提取特徵中...")
    
    # --- 關鍵修改：手動轉 Tensor ---
    tensor1 = preprocess_image(img1, transform).to(device)
    tensor2 = preprocess_image(img2, transform).to(device)
    
    with torch.no_grad():
        # 直接呼叫 model 而不是 predictor
        feat1 = model(tensor1)
        feat2 = model(tensor2)

    # 計算相似度
    similarity = F.cosine_similarity(feat1, feat2).item()

    print("-" * 30)
    print(f"【FastReID 辨識結果】")
    print(f"相似度分數: {similarity:.4f}")
    print("-" * 30)

    if similarity > 0.7:
        result_text = "SAME Car (Pass)"
        color = (0, 255, 0)
    else:
        result_text = "DIFFERENT Car (Fail)"
        color = (0, 0, 255)
    
    print(f"判定: {result_text}")

    # 畫圖
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    vis_h = max(h1, h2)
    vis_w = w1 + w2
    vis = np.zeros((vis_h, vis_w, 3), dtype=np.uint8)
    vis[:h1, :w1] = img1
    vis[:h2, w1:] = img2
    
    # 1. 顯示分數 (Score) - 放大
    # 參數說明: (圖片, 文字, 座標(x,y), 字型, 大小, 顏色, 粗細)
    # 把大小從 1 改成 2.5，粗細從 2 改成 4，座標稍微往下移以免切到
    cv2.putText(vis, f"Score: {similarity:.4f}", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)
    
    # 2. 顯示判定結果 (Pass/Fail) - 放大
    # 把大小從 0.8 改成 2.0，粗細改成 3，Y座標往下移到 160
    cv2.putText(vis, result_text, (20, 160), 
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 3)
    
    cv2.namedWindow("FastReID Result", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("FastReID Result", 800, 400)
    cv2.imshow("FastReID Result", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()