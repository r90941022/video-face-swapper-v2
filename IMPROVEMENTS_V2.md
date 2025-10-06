# Video Face Swapper V2 - 改進計劃

## 研究成果總結

基於最新的學術研究和商業實踐 (2024-2025)，我們找到了以下解決方案：

### 問題 1: 遮擋物處理 (Occlusion Handling)

**問題描述:**
- 臉上或旁邊有遮擋物時，遮擋物會被 swapped face 蓋住
- 遮擋物稍微消失或臉上有奇怪的 effect

**解決方案 (基於最新研究):**

1. **FaceShifter HEAR-Net 方法** (2019, Microsoft & Peking University)
   - 使用 Heuristic Error Acknowledging Refinement Network
   - 自監督方式恢復異常區域，無需手動標註

2. **AmazingFS Framework** (2024年7月)
   - AmazingSeg 網絡專門處理頭髮、眼鏡等遮擋
   - 改進的 TernausNet 架構
   - Source-Target Attention Mechanism (STAM)

3. **Picsi.AI Fix Occlusion** (2025年3月)
   - 使用先進 AI 檢測遮擋物體
   - 智能保留遮擋物於臉部交換過程

**實作方法:**
```python
# 1. 臉部分割遮擋檢測
- 使用 face parsing 模型識別遮擋區域
- BiSeNet 或 face-parsing.PyTorch

# 2. 遮擋 mask 生成
- 檢測頭髮、手、物體等遮擋
- 生成 occlusion mask

# 3. 選擇性融合
- 只在非遮擋區域應用 face swap
- 保留原始遮擋物

# 4. 邊緣平滑
- 使用 Poisson blending 或 alpha blending
- 確保遮擋物邊緣自然
```

### 問題 2: 錯誤的臉部選擇 (Wrong Face Detection)

**問題描述:**
- 在前幾百幀找 face to be swapped 時會找錯
- 把 target swap 到另一個錯的臉上

**Hint 利用:**
- Face to be swapped 和 target face 都是女士
- 可以使用性別作為過濾條件

**解決方案:**

1. **InsightFace 性別檢測**
   - InsightFace 內建 genderage 模型
   - 可以準確檢測性別

2. **多重篩選策略**
   ```python
   # 篩選條件優先級:
   1. 性別匹配 (必須是女性)
   2. 臉部大小 (最大的臉)
   3. 出現頻率 (最常出現)
   4. 臉部清晰度 (detection score)
   5. 正面角度 (landmark quality)
   ```

3. **Target Face 預處理**
   ```python
   # 從 30+ 張 target face 中:
   1. 檢測所有照片的性別
   2. 只保留女性照片
   3. 選擇最清晰、正面的照片作為參考
   ```

**實作方法:**
```python
# 1. 性別過濾
def filter_by_gender(faces, target_gender='F'):
    filtered_faces = []
    for face in faces:
        if face.gender == target_gender:  # InsightFace 提供
            filtered_faces.append(face)
    return filtered_faces

# 2. 改進 dominant face 選擇
def find_dominant_face_v2(faces_per_frame):
    # 先按性別過濾
    female_faces = filter_by_gender(faces_per_frame, 'F')

    # 再按原有邏輯 (頻率+大小+清晰度)
    return calculate_dominant_score(female_faces)
```

### 問題 3: 眼鏡 Artifacts (Glasses Artifacts)

**問題描述:**
- Target face 有戴眼鏡
- 原始 video 沒有眼鏡
- Swapped face 在眼鏡附近有 artifacts

**解決方案 (基於研究):**

1. **InsightFace 最新模型優化** (已知問題)
   - InsightFace 最新更新已優化眼鏡處理
   - 生成基於無眼鏡版本的圖像以避免重影效果

2. **眼鏡檢測與處理**
   ```python
   # 檢測 target face 是否有眼鏡
   - 使用 face parsing 檢測眼鏡區域
   - 如果有眼鏡，優先選擇無眼鏡的照片
   ```

3. **多張照片智能選擇**
   ```python
   # 從 30+ 張 target face 中:
   1. 檢測每張照片是否有眼鏡
   2. 優先使用無眼鏡的照片
   3. 如果全部都有眼鏡，選擇眼鏡最不明顯的
   4. 使用多張照片的 average embedding
   ```

4. **後處理改進**
   ```python
   # Face enhancement:
   - 使用 GFPGAN 或 CodeFormer
   - 專門針對眼鏡區域進行修復
   - Smooth blending around glasses region
   ```

**實作方法:**
```python
# 1. 眼鏡檢測
def detect_glasses(face_image):
    # 使用 face parsing 或簡單的 CV 方法
    # 返回是否有眼鏡 + 眼鏡區域 mask
    pass

# 2. 智能選擇 target face
def select_best_target_faces(target_images):
    candidates = []
    for img in target_images:
        has_glasses = detect_glasses(img)
        score = calculate_quality_score(img)
        if not has_glasses:
            score += 10  # 優先無眼鏡
        candidates.append((img, score))

    # 返回前 5 張最佳照片
    return sorted(candidates, key=lambda x: x[1], reverse=True)[:5]

# 3. 使用 ensemble embedding
def create_ensemble_embedding(best_faces):
    embeddings = [extract_embedding(face) for face in best_faces]
    return np.mean(embeddings, axis=0)
```

## 實作優先級

### Phase 1: 性別過濾 (最重要) ✅ COMPLETED
- ✅ 修改 `face_detector.py` - 啟用性別檢測
- ✅ 修改 `dominant_analyzer.py` - 加入性別過濾
- ✅ 修改 `face_swapper.py` - target face 性別預檢測
- ✅ 修改 `main.py` - 傳遞 target_gender 參數
- ✅ 修改 `config.yaml` - 加入 gender_filter 和 target_gender 設定

### Phase 2: 遮擋處理
- ✅ 加入 face parsing 模型 (BiSeNet)
- ✅ 實作 occlusion mask 生成
- ✅ 修改 face swap 融合邏輯

### Phase 3: 眼鏡處理
- ✅ 實作眼鏡檢測
- ✅ 智能選擇 target faces
- ✅ Ensemble embedding

### Phase 4: 後處理增強
- ✅ 整合 GFPGAN 或 CodeFormer
- ✅ 邊緣平滑優化

## 新增依賴

```python
# Face parsing for occlusion detection
face-parsing.PyTorch  # BiSeNet

# Face enhancement
gfpgan  # 或 codeformer

# 可選: 更好的 blending
opencv-contrib-python
```

## 配置更新

```yaml
# config_v2.yaml
dominant_face:
  gender_filter: true          # 啟用性別過濾
  target_gender: "F"           # 只選擇女性臉部
  min_detection_score: 0.5     # 提高檢測門檻

face_swap:
  occlusion_aware: true        # 啟用遮擋感知
  use_face_parsing: true       # 使用臉部分割
  preserve_occlusions: true    # 保留遮擋物

target_face:
  filter_glasses: true         # 過濾眼鏡
  use_ensemble: true           # 使用 ensemble embedding
  num_best_faces: 5            # 使用最佳 5 張照片

enhancement:
  use_gfpgan: true            # 使用臉部增強
  blend_mode: "poisson"       # Poisson blending
```

## 測試計劃

1. **性別過濾測試**
   - 使用包含多個人的影片
   - 驗證只選擇女性臉部

2. **遮擋處理測試**
   - 使用有頭髮遮擋的影片
   - 使用有手或物體遮擋的影片

3. **眼鏡測試**
   - Target face 有眼鏡，source 無眼鏡
   - Target face 無眼鏡，source 有眼鏡

## 參考文獻

1. FaceShifter: Towards High Fidelity And Occlusion Aware Face Swapping (2019)
2. FaceDancer: Pose- and Occlusion-Aware High Fidelity Face Swapping (WACV 2023)
3. AmazingFS: A High-Fidelity and Occlusion-Resistant Video Face-Swapping Framework (2024)
4. REFace: Realistic and Efficient Face Swapping with Diffusion Models (WACV 2025)
5. InsightFace Official Documentation and Updates (2024-2025)
