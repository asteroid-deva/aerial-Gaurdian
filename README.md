# The Aerial Guardian

A robust pipeline for detecting and tracking persons and vehicles from a moving drone platform, explicitly handling high altitudes, small target sizes and significant camera motion. Built specifically to run efficiently on edge hardware or laptop GPUs (e.g., NVIDIA RTX 4050).

## Dataset Used
This project was built and tested using the **Validation Set of Task 4 MOT of the VisDrone Dataset**.
- **Download Link:** [VisDrone Validation Set (Google Drive)](https://drive.google.com/file/d/1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu/view?usp=sharing)
- **Official Repository:** [VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset)

## Setup Instructions

1. **Clone the repository:**
```bash
git clone https://github.com/asteroid-deva/aerial-Gaurdian.git
cd aerial_guardian
```

2. **Create a virtual environment and install dependencies:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. **Run the pipeline:**
Provide the path to a VisDrone sequence directory containing the images.
```bash
python pipeline.py --sequence_dir /path/to/VisDrone2019-MOT-val/sequences/uav0000137_00458_v --output_video tracked_output.mp4
```

## Summary Report

### 1. Architecture and Small Object Detection
Standard object detection models struggle immensely with drone imagery because drones operate at high altitudes, turning objects into sub-pixel targets. Merely downsampling a 4K drone image to a standard 640x640 YOLO input size completely destroys the target features.

**Our Approach:** We utilized **YOLOv8s** (a lightweight model suitable for edge compute) combined with **SAHI (Slicing Aided Hyper Inference)**. 
- SAHI slices the high-resolution input frame into smaller, overlapping patches (e.g., 512x512). 
- YOLOv8 runs inference on these individual patches, preserving the original resolution of the small targets.
- The resulting predictions are then merged back onto the full frame using Non-Maximum Suppression (NMS).
This approach dramatically increases recall for small objects without needing an unfeasibly large model or custom retraining.

### 2. Addressing "ID Switching" and Ego-Motion
Drones exhibit significant ego-motion (panning, tilting, translating). Standard tracking algorithms (like DeepSORT or early ByteTrack) rely heavily on a Kalman Filter predicting linear motion. When the camera moves suddenly, the Kalman Filter's prediction becomes misaligned with the next frame's detection, causing "ID switches".

**Our Approach:** We employed **ByteTrack** (via the `supervision` library). ByteTrack excels because it associates even low-confidence detections rather than simply discarding them, which is critical for small objects that fluctuate in confidence. To further mitigate ego-motion, we implemented short memory buffers (`trace_length=30`) and strict temporal thresholds. In an advanced iteration (like BoT-SORT), sparse optical flow or ORB keypoints are used to calculate the affine transformation matrix between frames, compensating for the camera movement prior to the Kalman Filter update.

### 3. Adapting to Edge Hardware (NVIDIA Jetson)
To run this pipeline on edge devices like the NVIDIA Jetson Orin Nano, the following adaptations are required:
*   **TensorRT Export:** We would export the YOLOv8 PyTorch `.pt` model to a TensorRT engine (`.engine`). This optimizes the network graph and utilizes INT8 or FP16 precision, bypassing Python overhead for raw inference.
*   **DeepStream SDK:** Instead of OpenCV for frame reading and drawing, we would deploy the logic inside an NVIDIA DeepStream pipeline. DeepStream processes the video entirely on the GPU via hardware decoders/encoders, eliminating the CPU bottleneck.
*   **SAHI Optimization:** On edge devices, SAHI slicing can become a bottleneck. We would implement Batched Inference for the slices, feeding multiple patches to TensorRT simultaneously to maximize GPU utilization.

### 4. Engineering Trade-Offs (FPS vs. Precision)
For this test, running on an **NVIDIA RTX 4050 Laptop GPU**:
*   **Performance (FPS):** The pipeline achieves roughly **12 - 15 FPS** when processing 1080p drone imagery with SAHI slicing enabled (512x512 patches, 20% overlap). *(Note: Running this pipeline on a standard CPU drops the performance to ~0.33 FPS due to the heavy slicing overhead).*
*   **Precision Trade-off:** Using SAHI greatly improves precision for sub-pixel small objects but trades off raw FPS due to running inference multiple times per frame. If real-time speed (>30 FPS) is strictly required over recall, SAHI can be disabled or the slice sizes increased at the cost of missing the smallest targets.
*   **Model Footprint:** The model size is kept well under the 300MB limit (YOLOv8s is ~22MB).
*   **Tracking Optimization:** By filtering specifically for the target classes (`Persons`), we reduce the ByteTrack association overhead, ensuring the tracking loop remains lightning fast.

### 5. Adapting for Custom Classes and Datasets

#### Detecting Cars or Multiple Objects
By default, the pipeline is configured to strictly track "Persons" (Class ID `0`). However, because YOLOv8s is pre-trained on the COCO dataset, it inherently recognizes 80 different object categories. 

**Common COCO Class IDs for Drones:**
- `0`: Person
- `1`: Bicycle
- `2`: Car
- `3`: Motorcycle
- `5`: Bus
- `7`: Truck

**Code Changes Required:**
To detect cars, or to detect *multiple* types of objects at the exact same time, you only need to modify the `TARGET_CLASSES` array on **Line 34** of `pipeline.py`.

```python
# To detect ONLY Cars:
TARGET_CLASSES = [2]

# To detect Persons, Cars, Buses, and Trucks simultaneously:
TARGET_CLASSES = [0, 2, 5, 7]
```

#### Running on Different Datasets
If you have your own drone video frames or a completely new dataset, follow these steps:

1. **Change the Directory Path:**
   Point the pipeline to your new folder of sequential images using the `--sequence_dir` command-line argument.
   ```bash
   python pipeline.py --sequence_dir /path/to/your/new_dataset_images/ --output_video new_output.mp4
   ```


