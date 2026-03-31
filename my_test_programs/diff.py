import cv2
import numpy as np
import torch
import torch.nn.functional as F
import os
import sys
import time
import itertools
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# ==========================================
# ⚙️ 系統設定區
# ==========================================
INPUT_FOLDER = 'database_fake'            # 您的測試圖片資料夾
OUTPUT_ROOT = 'output_algorithm_diff'     # 差異對比輸出根目錄

# 模型路徑設定
YOLO_CAR_MODEL = 'best.pt'      # 或 front_best.pt
YOLO_PLATE_MODEL = 'plate.pt'

# FastReID 設定
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fastreid.config import get_cfg
from fastreid.engine import DefaultPredictor
MODEL_WEIGHTS = "model_best.pth"
CONFIG_FILE = "configs/VeRi/sbs_R50-ibn.yml"

# SIFT 設定
SIFT_N_FEATURES = 800
# ==========================================

# --- [模組 1] FastReID 相關函式 ---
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

# --- [模組 2] YOLO 裁切與車牌遮蔽 ---
def crop_car_from_image(model_car, img_bgr_full):
    if img_bgr_full is None: return None
    results = model_car(img_bgr_full, conf=0.8, save=False, verbose=False)
    if len(results[0].boxes.xyxy) > 0:
        x1, y1, x2, y2 = map(int, results[0].boxes.xyxy[0]) 
        return img_bgr_full[y1:y2, x1:x2].copy()
    return None

def mask_plate_on_cropped(img_cropped, model_plate):
    """只對車輛裁切圖進行車牌遮蔽 (給 SIFT 用)"""
    img_masked = img_cropped.copy()
    results = model_plate(img_masked, conf=0.5, save=False, verbose=False)
    for res in results:
        for box in res.boxes.xyxy:
            px1, py1, px2, py2 = map(int, box)
            cv2.rectangle(img_masked, (px1, py1), (px2, py2), (0, 0, 0), -1)
    return img_masked

# --- [模組 3] SIFT 相關函式 ---
def ensure_gray2d(image):
    if image.ndim == 3 and image.shape[2] == 1:
        image = image.squeeze(axis=2)
    return image

def adjust_hsv_lightness_by_percentile(image, low=3, high=97):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    vmin, vmax = float(np.percentile(v, low)), float(np.percentile(v, high))
    if vmax <= vmin:
        v_new = v.copy()
    else:
        v_new = ((v.astype(np.float32) - vmin) / (vmax - vmin) * 255.0)
        v_new = np.clip(v_new, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((h, s, v_new)), cv2.COLOR_HSV2BGR)

def resize_max_width(img, max_width=480):
    h, w = img.shape[:2]
    if w > max_width: 
        scale = max_width / w
        new_h = int(h * scale)
        return cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return img

def zoom_queryImage(sampleImage, queryImage):
    sy, sx = sampleImage.shape[:2]
    qy, qx = queryImage.shape[:2]
    if qy == 0 or qx == 0: return queryImage
    zoomscale = ((sy / qy)+(sx / qx))/2
    new_size = (int(qx * zoomscale), int(qy * zoomscale))
    return cv2.resize(queryImage, new_size, interpolation=cv2.INTER_LINEAR)

def edgedetect(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    _, dilated = cv2.threshold(dilated, 127, 255, cv2.THRESH_BINARY)
    return dilated // 255

def edgeup(image):
    image = ensure_gray2d(image)
    h, w = image.shape[:2]
    top = ensure_gray2d(image[:h//2, :])
    bot = ensure_gray2d(image[h//2:, :])
    bot_blur = ensure_gray2d(cv2.GaussianBlur(bot, (21, 21), 0))
    bot_sharp = ensure_gray2d(cv2.addWeighted(bot, 1.5, bot_blur, -0.5, 0))
    return ensure_gray2d(np.vstack((top, bot_sharp)))

def getMatchNum(matches, ratio, sampleImage, queryImage, sedImage, qedImage, kp1, kp2):
    count, matchNum = 0, 0
    sheight, swidth = sampleImage.shape[:2]
    qheight, qwidth = queryImage.shape[:2]
    scentery, qcentery = sheight / 2, qheight / 2
    scalex = ((swidth / 10) + (qwidth / 10)) / 2
    scaley = ((sheight / 10) + (qheight / 10)) / 2
    
    mask_super = [[0, 0] for i in range(len(matches))]
    mask_normal = [[0, 0] for i in range(len(matches))]
    
    for i, (m, n) in enumerate(matches):
        pt1, pt2 = kp1[m.queryIdx].pt, kp2[m.trainIdx].pt
        dis, seat, check = 1, False, False
        
        if (pt1[1] < scentery or pt2[1] < qcentery):
            dis *= (sedImage[int(pt1[1])][int(pt1[0])] * qedImage[int(pt2[1])][int(pt2[0])] + 1)
        else:
            dis *= 1.5
        
        if ((abs(pt1[0] - pt2[0]) < scalex) and (abs(pt1[1] - pt2[1]) < scaley)):
            dis *= 2
            seat = True
            
        if (m.distance < ratio * n.distance):
            dis *= 2
            check = True
            
        if (seat and check):
            dis *= 5
            mask_super[i] = [1, 0]
            matchNum += dis
            count += dis
        elif (seat or check):
            mask_normal[i] = [1, 0]
            matchNum += dis
            count += dis
        else:
            count += dis
            
    return (matchNum, mask_super, mask_normal, count)

def run_sift(img1_cropped, img2_cropped, model_plate):
    """執行車牌遮蔽與 SIFT 比對，回傳分數與視覺化圖片"""
    img1_masked = mask_plate_on_cropped(img1_cropped, model_plate)
    img2_masked = mask_plate_on_cropped(img2_cropped, model_plate)
    
    img1_adj = adjust_hsv_lightness_by_percentile(img1_masked)
    img2_adj = adjust_hsv_lightness_by_percentile(img2_masked)
    sImg = cv2.cvtColor(img1_adj, cv2.COLOR_BGR2GRAY)
    qImg = cv2.cvtColor(img2_adj, cv2.COLOR_BGR2GRAY)
    
    sImg = resize_max_width(sImg, max_width=480)
    qImg = resize_max_width(qImg, max_width=480)
    qImg = zoom_queryImage(sImg, qImg)
    
    sedImg = edgedetect(sImg)        
    qedImg = edgedetect(qImg)
    sImg = edgeup(sImg)              
    qImg = edgeup(qImg)

    sift = cv2.SIFT_create(nfeatures=SIFT_N_FEATURES)
    kp1, des1 = sift.detectAndCompute(sImg, None)
    kp2, des2 = sift.detectAndCompute(qImg, None)
    
    matchRatio = 0.0
    vis_img = None
    
    if des1 is not None and des2 is not None and len(des1) > 2 and len(des2) > 2:
        flann = cv2.FlannBasedMatcher(dict(algorithm=0, trees=5), dict(checks=50))
        matches = flann.knnMatch(des1, des2, k=2)
        matchNum, mask_super, mask_normal, count = getMatchNum(matches, 0.85, sImg, qImg, sedImg, qedImg, kp1, kp2)
        if count > 0:
            matchRatio = matchNum * 100 / count

        drawParamsNormal = dict(matchColor=(255, 0, 0), singlePointColor=(200, 200, 200), matchesMask=mask_normal, flags=0)
        vis_img = cv2.drawMatchesKnn(sImg, kp1, qImg, kp2, matches, None, **drawParamsNormal)
        drawParamsSuper = dict(matchColor=(0, 0, 255), singlePointColor=None, matchesMask=mask_super, flags=4)
        vis_img = cv2.drawMatchesKnn(sImg, kp1, qImg, kp2, matches, vis_img, **drawParamsSuper)
        
    return matchRatio, vis_img

# --- [主程式] 雙演算法比對與差異分類 ---
def main():
    # 建立四個差異分類資料夾
    folders = {
        "00_10": os.path.join(OUTPUT_ROOT, 'Diff_00_10'),
        "10_20": os.path.join(OUTPUT_ROOT, 'Diff_10_20'),
        "20_30": os.path.join(OUTPUT_ROOT, 'Diff_20_30'),
        "30_plus": os.path.join(OUTPUT_ROOT, 'Diff_30_plus')
    }
    for path in folders.values():
        os.makedirs(path, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 啟動雙演算法差異對比系統 (Using {device})")

    # 1. 載入模型
    print("--- 載入模型中 ---")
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

    # 2. 提取特徵快取 (加速比對)
    valid_exts = {'.png', '.jpg', '.jpeg'}
    files = sorted([f for f in os.listdir(INPUT_FOLDER) if os.path.splitext(f)[1].lower() in valid_exts])
    
    print(f"\n--- 階段一：提取特徵快取 (共 {len(files)} 張) ---")
    data_cache = {}
    for i, fname in enumerate(files):
        path = os.path.join(INPUT_FOLDER, fname)
        img_full = cv2.imread(path)
        if img_full is None: continue
        
        crop_img = crop_car_from_image(yolo_car, img_full)
        if crop_img is not None:
            # FastReID 提取特徵 (無車牌遮蔽，以保留全局特徵)
            tensor_img = preprocess_image(crop_img, transform, device)
            with torch.no_grad():
                feat = reid_model(tensor_img).cpu() 
            data_cache[fname] = {'img_cropped': crop_img, 'feat': feat}
        
        print(f"[{i+1}/{len(files)}] 處理完成: {fname}", end="\r")
    print("\n快取建立完成！")

    # 3. 兩兩比對與分類
    pairs = list(itertools.combinations(data_cache.keys(), 2))
    total_pairs = len(pairs)
    print(f"\n--- 階段二：雙演算法比對與分類 (共 {total_pairs} 組) ---")
    
    # 統計數量
    stats_counts = {"00_10": 0, "10_20": 0, "20_30": 0, "30_plus": 0}
    start_time = time.time()

    for idx, (name1, name2) in enumerate(pairs):
        d1, d2 = data_cache[name1], data_cache[name2]
        n1, n2 = os.path.splitext(name1)[0], os.path.splitext(name2)[0]
        
        # [算法 1] FastReID 計算分數
        reid_score = F.cosine_similarity(d1['feat'], d2['feat']).item() * 100
        reid_score = max(0.0, min(100.0, reid_score))
        
        # [算法 2] SIFT 計算分數 (內部會自動進行車牌遮蔽)
        sift_score, vis_img = run_sift(d1['img_cropped'], d2['img_cropped'], yolo_plate)
        
        # [計算差異與分類]
        diff = abs(reid_score - sift_score)
        
        if diff <= 10.0:
            target_key = "00_10"
        elif diff <= 20.0:
            target_key = "10_20"
        elif diff <= 30.0:
            target_key = "20_30"
        else:
            target_key = "30_plus"
            
        stats_counts[target_key] += 1
        target_folder = folders[target_key]

        # [生成對比報告圖片]
        if vis_img is None:
            # 如果 SIFT 失敗找不到點，建立一張單純並排的圖
            h1, w1 = d1['img_cropped'].shape[:2]
            h2, w2 = d2['img_cropped'].shape[:2]
            vis_h, vis_w = max(h1, h2), w1 + w2
            vis_img = np.zeros((vis_h, vis_w, 3), dtype=np.uint8)
            vis_img[:h1, :w1] = d1['img_cropped']
            vis_img[:h2, w1:w1+w2] = d2['img_cropped']
            
        # 在圖片左上方畫一個半透明的黑底背景，讓文字更清楚
        overlay = vis_img.copy()
        cv2.rectangle(overlay, (5, 5), (400, 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)

        # 寫上兩種演算法的分數與差異值
        cv2.putText(vis_img, f"Pair: {n1} vs {n2}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(vis_img, f"FastReID: {reid_score:.2f}%", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2) # Yellow
        cv2.putText(vis_img, f"SIFT    : {sift_score:.2f}%", (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)   # Green
        
        # 差異值用紅色或白色標示 (差異大於 20 標紅色警告)
        diff_color = (0, 0, 255) if diff > 20.0 else (255, 255, 255)
        cv2.putText(vis_img, f"Diff    : {diff:.2f}%", (15, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, diff_color, 2)
        
        # 存檔
        save_name = f"diff_{diff:.1f}_{n1}_{n2}.jpg"
        cv2.imwrite(os.path.join(target_folder, save_name), vis_img)
        
        if (idx + 1) % 50 == 0:
            print(f"進度: {idx+1}/{total_pairs} 組完成")

    # --- [輸出統計報告] ---
    elapsed = time.time() - start_time
    print("\n" + "="*50)
    print("       📊 雙演算法差異分析 統計報告       ")
    print("="*50)
    print(f"總比對數量: {total_pairs} 組 (耗時 {elapsed:.2f} 秒)")
    print("-" * 50)
    print(f"📁 差異 00 ~ 10%: {stats_counts['00_10']:>5} 組 (高度一致)")
    print(f"📁 差異 10 ~ 20%: {stats_counts['10_20']:>5} 組 (輕微浮動)")
    print(f"📁 差異 20 ~ 30%: {stats_counts['20_30']:>5} 組 (顯著分歧)")
    print(f"📁 差異  > 30 % : {stats_counts['30_plus']:>5} 組 (極端矛盾案例)")
    print("="*50)
    print(f"所有結果圖已儲存至: {OUTPUT_ROOT}/")

if __name__ == "__main__":
    main()