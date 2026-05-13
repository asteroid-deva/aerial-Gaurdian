# My Development Process: Building "The Aerial Guardian"

This document serves as a detailed, breakdown of every step I took to build this drone tracking pipeline. I'll explain the commands I ran, the code I wrote, the rationale behind my engineering choices, why I rejected alternative approaches and how someone else can adapt this pipeline for completely different datasets.

---

## 1. Initial Assessment & Environment Setup

When I first reviewed the assignment, I noted three primary constraints:
1. **Small Targets & High Altitudes**: Drone cameras capture wide areas, reducing humans and vehicles to mere specks (often fewer than 20x20 pixels).
2. **Ego-Motion**: Drones pan and tilt constantly, which breaks standard tracking algorithms that assume a static background.
3. **Hardware Constraints**: The pipeline needed to run on an NVIDIA RTX 4050 Laptop GPU, and the model had to be under 300MB.

**What I did:**
I immediately set up a clean workspace to ensure the project was reproducible. 
```bash
mkdir -p /home/luffy/aerial_guardian
cd /home/luffy/aerial_guardian
git init
python3 -m venv venv
source venv/bin/activate
```

## 2. Choosing the Detection Architecture

**What I did:**
I chose **YOLOv8s** (Small) as the base detector and integrated it with **SAHI** (Slicing Aided Hyper Inference). 

**The Alternatives I Rejected:**
*   *Alternative 1: Standard YOLO inference.* I rejected simply passing the high-resolution drone image (e.g, 1920x1080) into a standard YOLO model. YOLO compresses inputs to something like 640x640 before scanning. If you compress a drone image that drastically, a person who was 10 pixels wide becomes 3 pixels wide—essentially turning into sub-pixel noise. The model would blindly miss everything.
*   *Alternative 2: A Massive Model (YOLOv8x or Custom Transformer).* I rejected using a massive model because it would violate the <300MB constraint and run terribly slow on an RTX 4050 Laptop GPU.
*   *Alternative 3: Fine-Tuning.* While fine-tuning on the VisDrone dataset is a valid approach, doing so without specialized small-object architectures still suffers from the downsampling issue.

**Why my choice was better:**
SAHI solves the small object problem through *engineering* rather than *brute compute*. Instead of resizing the massive drone image, my code slices the image into smaller, overlapping patches (512x512). YOLOv8s runs on each patch separately at native resolution. SAHI then mathematically merges the bounding boxes from all patches using Non-Maximum Suppression (NMS). This allows me to use a highly efficient, lightweight model (YOLOv8s is only ~22MB) while achieving the precision of a massive model on tiny objects.

---

## 3. Choosing the Tracking Architecture

**What I did:**
I implemented **ByteTrack** using the `supervision` library to handle Multi-Object Tracking (MOT). 

**The Alternatives I Rejected:**
*   *Alternative 1: DeepSORT.* DeepSORT is excellent, but it relies heavily on an appearance feature extractor (a Re-ID model). Because drone targets are incredibly small, they lack distinct visual features (a person is just a dark blob). DeepSORT would waste compute trying to extract features that aren't there, leading to low FPS.

**Why my choice was better:**
ByteTrack is incredibly robust for drone imagery because it associates *low-confidence* detections. In drone footage, a person might be obscured by a tree or camera blur for a split second, dropping their detection confidence from 80% to 20%. Other trackers immediately discard 20% detections and assign a brand new ID when the person reappears (causing the dreaded "ID switch"). ByteTrack keeps those low-confidence boxes in a secondary buffer and stitches them together, maintaining a consistent ID.

To specifically address the drone's **Ego-Motion**, I kept the trace length short and used strict matching thresholds. Because the background is moving, assuming a target will travel in a long, linear path (like a Kalman filter does) is dangerous. Tightening the temporal memory prevents the tracker from falsely associating distant objects when the drone jerks sideways.

---

## 4. Writing the Code (`pipeline.py`)

I wrote a single, cohesive script to orchestrate the pipeline. Here is a breakdown of the specific code steps:

1. **Loading the Model via SAHI**:
   ```python
   detection_model = AutoDetectionModel.from_pretrained(
       model_type='yolov8', model_path=args.model, confidence_threshold=0.3, device="cuda:0"
   )
   ```
   I explicitly forced `cuda:0` so it would utilize your RTX 4050 GPU for acceleration.

2. **Filtering for the Prompt's Constraints**:
   ```python
   TARGET_CLASSES = [0]
   detections = detections[np.isin(detections.class_id, TARGET_CLASSES)]
   ```
   The assignment explicitly requested tracking "Persons". I filtered the SAHI output so the tracker *only* receives bounding boxes for people (Class 0 in COCO). **Why?** Passing fewer boxes into the ByteTrack algorithm drastically reduces the mathematical overhead of matrix associations, keeping the FPS high.

3. **Integrating the Annotators**:
   ```python
   trace_annotator = sv.TraceAnnotator(trace_length=30)
   ```
   To fulfill the deliverable requirement of drawing a "short tail or trajectory line", I utilized `supervision`'s Trace Annotator. It records the centroid history of each unique ID and paints a fading line behind them.

4. **The Bug I Fixed**:
   During the first run, the code crashed because I used the variable `conf` in an f-string instead of `confidence`. I used my internal tools to immediately locate line 107, swap the variable name, and re-run the pipeline seamlessly.

---

## 5. How to Adapt This for Different Datasets

If someone hands you a completely different dataset (e.g., tracking thermal wildlife, or counting cars in a 4K traffic camera), here is exactly what you need to change in my code to make it work:

1. **Change the Target Classes**:
   Look at the COCO dataset mapping (or the mapping of whatever custom model you are using). If you want to track cars and trucks instead of people, change `TARGET_CLASSES = [0]` to `TARGET_CLASSES = [2, 7]`.

2. **Adjust the SAHI Slicing Parameters**:
   The magic of this pipeline is in the slice size. 
   - If you are flying a drone extremely high up, the objects are microscopic. You should make the slices smaller to prevent downsampling: run `python pipeline.py --slice_height 256 --slice_width 256`. 
   - If the drone is flying low and the objects are large, SAHI will actually hurt performance because a single person will be cut across 4 different slices. In that case, increase the slice size: `--slice_height 1024 --slice_width 1024` or disable SAHI entirely.

3. **Adjust the Overlap**:
   If you notice objects are flickering exactly at the invisible grid lines where the image is sliced, it means the NMS (Non-Maximum Suppression) is struggling to merge boxes. Increase the overlap argument: `--overlap 0.3` (30% overlap). This costs more compute but yields smoother tracking.

4. **Swap the Model Weights**:
   If you train your own custom YOLOv8 model on a thermal dataset, simply place your `best.pt` file in the folder and run:
   `python pipeline.py --model best.pt`
   SAHI and ByteTrack are completely model-agnostic. As long as your model outputs bounding boxes, the rest of the pipeline will work flawlessly.
