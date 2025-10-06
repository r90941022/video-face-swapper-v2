# GPU Auto-Selection Feature

## Overview
Video-changer2 現在支持自動選擇負載最輕的 GPU，不再需要手動指定 GPU ID。

## 功能特點

### 1. 自動選擇最佳 GPU
系統會自動檢測所有可用的 GPU，並選擇負載最輕的一個：
- **GPU Utilization** (60% 權重): GPU 計算使用率
- **Memory Usage** (40% 權重): GPU 記憶體使用率
- **Load Score** = (GPU_Util × 0.6) + (Mem_Usage × 0.4)
- 選擇 Load Score 最低的 GPU

### 2. 配置方式

在 `config.yaml` 中設置：

```yaml
hardware:
  execution_provider: cuda
  gpu_id: auto  # 自動選擇負載最輕的 GPU
```

或指定特定 GPU：

```yaml
hardware:
  execution_provider: cuda
  gpu_id: 0  # 使用 GPU 0
  # gpu_id: 1  # 使用 GPU 1
  # gpu_id: 2  # 使用 GPU 2
```

### 3. 工作原理

#### nvidia-smi 查詢
系統使用 `nvidia-smi` 查詢每個 GPU 的狀態：

```bash
# 查詢 GPU utilization
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0

# 查詢 GPU memory
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits -i 0
```

#### Load Score 計算
```python
# GPU 0: 30% util, 8000/24000 MB used (33.3% mem usage)
load_score_0 = (30 × 0.6) + (33.3 × 0.4) = 18 + 13.3 = 31.3

# GPU 1: 80% util, 20000/24000 MB used (83.3% mem usage)
load_score_1 = (80 × 0.6) + (83.3 × 0.4) = 48 + 33.3 = 81.3

# 選擇 GPU 0 (load_score 更低)
```

## 修改的文件

### 1. src/gpu_utils.py
新增功能：
- `get_gpu_utilization(gpu_id)` - 查詢 GPU 使用率
- `get_gpu_load_score(gpu_id)` - 計算 GPU 負載分數
- `select_best_gpus(num_gpus)` - 選擇最佳 GPU(s)

### 2. src/face_detector.py
新增參數：
- `gpu_id` - 指定使用的 GPU ID
- 在 `initialize()` 中使用 `ctx_id=gpu_id`

### 3. main.py
在 `step_2_detect_faces()` 中：
- 檢查 `gpu_id == 'auto'`
- 調用 `select_best_gpus()` 自動選擇
- 傳遞選定的 GPU ID 給 FaceDetector

### 4. config.yaml
更新設定：
```yaml
gpu_id: auto  # 從固定的 0 改為 auto
```

## 使用示例

### 查看 GPU 狀態
```bash
nvidia-smi
```

輸出示例：
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.85.12    Driver Version: 525.85.12    CUDA Version: 12.0     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  NVIDIA A100        Off  | 00000000:00:04.0 Off |                    0 |
| N/A   45C    P0    50W / 250W |   2000MiB / 40960MiB |     20%      Default |
+-------------------------------+----------------------+----------------------+
|   1  NVIDIA A100        Off  | 00000000:00:05.0 Off |                    0 |
| N/A   68C    P0   220W / 250W |  35000MiB / 40960MiB |     95%      Default |
+-------------------------------+----------------------+----------------------+
```

### 運行時輸出
當使用 `gpu_id: auto` 時，系統會輸出：

```
Auto-selected 1 least-loaded GPU(s): [0]
  GPU 0: 20% util, 38960 MB free, load score: 17.0
InsightFace initialized with providers: ['CUDAExecutionProvider', 'CPUExecutionProvider'], GPU: 0
```

## 優點

1. **自動化**: 不需要手動檢查哪個 GPU 有空
2. **智能調度**: 考慮 GPU 使用率和記憶體使用情況
3. **靈活性**: 可以選擇自動或手動指定
4. **多任務友好**: 在有多個任務運行時，新任務會自動分配到最空閒的 GPU

## 注意事項

1. **需要 nvidia-smi**: 系統需要安裝 NVIDIA 驅動和 nvidia-smi 工具
2. **即時狀態**: GPU 選擇在程式啟動時進行，不會在運行中動態切換
3. **單 GPU 選擇**: 目前默認選擇 1 個最佳 GPU（可以修改 `num_gpus` 參數支持多 GPU）
4. **兼容性**: 如果 nvidia-smi 不可用，系統會回退到 PyTorch 的 GPU 檢測

## 未來改進

- [ ] 支持在多個 GPU 之間分配幀處理任務
- [ ] 動態負載監控，在處理長視頻時可以重新分配 GPU
- [ ] 支持 GPU 池管理，多個進程可以協調使用 GPU
