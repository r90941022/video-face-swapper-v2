# Phase 1: Gender Filtering - Implementation Summary

## Status: ✅ COMPLETED

## Overview
Phase 1 implements gender-aware face detection and filtering to solve Problem #2: Wrong face selection in videos with multiple people. By filtering faces by gender (female in this case), the system will only consider the correct face for swapping.

## Changes Made

### 1. face_detector.py
**Location**: `/home/user/hjchen/OpenVoice/Reference/video-changer2/src/face_detector.py`

**Changes**:
- Modified `DetectedFace` dataclass to include:
  - `gender: Optional[str] = None` - 'M' for male, 'F' for female
  - `age: Optional[int] = None` - Estimated age

- Modified `detect_faces()` method to extract gender and age from InsightFace:
  ```python
  if hasattr(face, 'gender'):
      gender = 'F' if face.gender == 0 else 'M'  # InsightFace: 0=female, 1=male
  if hasattr(face, 'age'):
      age = int(face.age)
  ```

### 2. dominant_analyzer.py
**Location**: `/home/user/hjchen/OpenVoice/Reference/video-changer2/src/dominant_analyzer.py`

**Changes**:
- Added `target_gender` parameter to `__init__()`:
  ```python
  def __init__(self, ..., target_gender: Optional[str] = None)
  ```

- Added gender filtering in `analyze()` method:
  ```python
  if self.target_gender:
      logger.info(f"Filtering faces by gender: {self.target_gender}")
      detection_results = self._filter_by_gender(detection_results)
  ```

- Implemented `_filter_by_gender()` method:
  - Filters detection results to only include faces matching target gender
  - Logs statistics about filtered faces
  - Returns filtered detection results

### 3. face_swapper.py
**Location**: `/home/user/hjchen/OpenVoice/Reference/video-changer2/src/face_swapper.py`

**Changes**:
- Added `target_gender` parameter to `prepare_target_faces()`:
  ```python
  def prepare_target_faces(self, ..., target_gender: Optional[str] = None)
  ```

- Added gender filtering logic:
  ```python
  if target_gender:
      filtered_faces = [f for f in faces if f.gender == target_gender]
      if len(filtered_faces) == 0:
          logger.warning(f"No {target_gender} face detected in: {img_path}")
          continue
      faces = filtered_faces
  ```

### 4. main.py
**Location**: `/home/user/hjchen/OpenVoice/Reference/video-changer2/main.py`

**Changes**:
- Modified `step_3_analyze_dominant_face()` to read gender filter config and pass to analyzer:
  ```python
  target_gender = None
  if self.config['dominant_face'].get('gender_filter', False):
      target_gender = self.config['dominant_face'].get('target_gender')

  self.dominant_analyzer = DominantFaceAnalyzer(
      ...,
      target_gender=target_gender
  )
  ```

- Modified `step_4_prepare_target_faces()` to pass gender filter to swapper:
  ```python
  target_gender = None
  if self.config['dominant_face'].get('gender_filter', False):
      target_gender = self.config['dominant_face'].get('target_gender')

  self.target_faces = self.face_swapper.prepare_target_faces(
      target_image_paths,
      self.face_detector,
      target_gender=target_gender
  )
  ```

### 5. config.yaml
**Location**: `/home/user/hjchen/OpenVoice/Reference/video-changer2/config.yaml`

**Changes**:
- Added gender filtering configuration to `dominant_face` section:
  ```yaml
  dominant_face:
    # ... existing config ...
    gender_filter: true           # Enable gender filtering (V2 feature)
    target_gender: F              # Target gender: 'M' for male, 'F' for female, null to disable
  ```

## How It Works

### Detection Phase
1. InsightFace buffalo_l model detects faces and provides gender/age attributes
2. `face_detector.py` extracts and stores gender ('F' or 'M') for each detected face

### Filtering Phase - Video Analysis
1. When `gender_filter: true` in config, `dominant_analyzer.py` filters all detected faces
2. Only faces matching `target_gender` (e.g., 'F' for female) are considered for dominant face analysis
3. This ensures the wrong person (e.g., male) is never selected as the face to swap

### Filtering Phase - Target Face Preparation
1. When preparing target faces from images, `face_swapper.py` also filters by gender
2. Only target face images matching the specified gender are used
3. This ensures consistency between source and target genders

## Benefits

1. **Solves Wrong Face Selection**: By filtering by gender, the system will only consider female faces when both the source and target are female, preventing the system from accidentally selecting a male face in the video.

2. **Automatic Detection**: No manual annotation needed - InsightFace's built-in gender detection is used automatically.

3. **Configurable**: Can be easily enabled/disabled via `config.yaml` without code changes.

4. **Logging**: Provides detailed logs showing:
   - Total faces detected
   - Faces matching target gender
   - Faces filtered out

## Usage

To enable gender filtering:

1. Edit `config.yaml`:
   ```yaml
   dominant_face:
     gender_filter: true
     target_gender: F  # or 'M' for male
   ```

2. Run the pipeline normally:
   ```bash
   python main.py --source input/video.mp4 --target target_images/ --output output/result.mp4 --auto
   ```

3. Check logs for gender filtering statistics:
   ```
   Filtering faces by gender: F
   Gender filtering results:
     - Total faces detected: 150
     - Faces matching gender 'F': 120
     - Filtered out: 30
   ```

## Testing Recommendations

1. **Multi-person Video**: Test with a video containing both male and female faces
2. **Gender Verification**: Verify that only the target gender is selected for swapping
3. **Target Face Filtering**: Ensure target face images are correctly filtered by gender
4. **Disable Test**: Test with `gender_filter: false` to ensure backward compatibility

## Next Steps

Phase 2: Occlusion Handling - Implement face parsing and occlusion-aware face swapping to preserve objects (hair, hands, glasses) that occlude the face.
