import cv2
import time
import numpy as np
import argparse
import os
import supervision as sv
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

def parse_args():
    parser = argparse.ArgumentParser(description="Aerial Guardian Pipeline")
    parser.add_argument("--sequence_dir", type=str, required=True, help="Path to VisDrone sequence folder")
    parser.add_argument("--output_video", type=str, default="output.mp4", help="Output MP4 file path")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="YOLO model path/name")
    parser.add_argument("--slice_height", type=int, default=512, help="SAHI slice height")
    parser.add_argument("--slice_width", type=int, default=512, help="SAHI slice width")
    parser.add_argument("--overlap", type=float, default=0.2, help="SAHI overlap ratio")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Initialize YOLOv8 model via SAHI AutoDetectionModel
    print(f"Loading {args.model} via SAHI...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path=args.model,
        confidence_threshold=0.3,
        device="cuda:0" # Uses RTX 4050 if available, else cpu. We'll rely on SAHI's default device parsing or force 'cuda:0'
    )
    
    # Target classes: COCO 'person' is 0. 'car' is 2, 'bus' is 5, 'truck' is 7.
    # The prompt highlighted "Persons" but also mentioned "vehicles". We track both for demonstration, but focus on Persons.
    TARGET_CLASSES = [0] # Tracking Persons primarily. Add [0, 2, 5, 7] for vehicles too.

    # 2. Initialize Tracker
    # ByteTrack is robust for MOT. supervision makes it easy.
    tracker = sv.ByteTrack(track_activation_threshold=0.3)
    
    # 3. Initialize Annotators for bounding boxes, labels, and trajectory tails
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER)
    trace_annotator = sv.TraceAnnotator(trace_length=30) # The "short tail"

    # 4. Read Images from sequence
    image_files = sorted([f for f in os.listdir(args.sequence_dir) if f.endswith(('.jpg', '.png'))])
    if not image_files:
        print("No images found in the specified sequence directory.")
        return

    # Video Writer setup
    first_image_path = os.path.join(args.sequence_dir, image_files[0])
    first_frame = cv2.imread(first_image_path)
    height, width, _ = first_frame.shape
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_video, fourcc, 30.0, (width, height))

    print(f"Starting processing of {len(image_files)} frames...")
    
    start_time = time.time()
    frames_processed = 0

    for idx, img_file in enumerate(image_files):
        img_path = os.path.join(args.sequence_dir, img_file)
        frame = cv2.imread(img_path)
        
        # --- DETECTION PHASE (SAHI) ---
        # Get sliced prediction (this handles the small objects at high altitudes)
        result = get_sliced_prediction(
            frame,
            detection_model,
            slice_height=args.slice_height,
            slice_width=args.slice_width,
            overlap_height_ratio=args.overlap,
            overlap_width_ratio=args.overlap,
            verbose=0
        )
        
        # Convert SAHI predictions to supervision Detections format
        sahi_boxes = []
        sahi_confidences = []
        sahi_class_ids = []
        
        for obj in result.object_prediction_list:
            sahi_boxes.append([obj.bbox.minx, obj.bbox.miny, obj.bbox.maxx, obj.bbox.maxy])
            sahi_confidences.append(obj.score.value)
            sahi_class_ids.append(obj.category.id)
            
        if len(sahi_boxes) > 0:
            detections = sv.Detections(
                xyxy=np.array(sahi_boxes),
                confidence=np.array(sahi_confidences),
                class_id=np.array(sahi_class_ids)
            )
        else:
            detections = sv.Detections.empty()

        # Filter detections for target classes (Persons)
        detections = detections[np.isin(detections.class_id, TARGET_CLASSES)]

        # --- TRACKING PHASE ---
        # Update tracker with current frame detections
        detections = tracker.update_with_detections(detections=detections)

        # --- ANNOTATION PHASE ---
        # Map COCO class IDs to human-readable names
        CLASS_NAMES_DICT = {
            0: "Person",
            1: "Bicycle",
            2: "Car",
            3: "Motorcycle",
            5: "Bus",
            7: "Truck"
        }

        labels = [
            f"ID:{tracker_id} {CLASS_NAMES_DICT.get(class_id, 'Object')} {confidence:.2f}"
            for confidence, class_id, tracker_id
            in zip(detections.confidence, detections.class_id, detections.tracker_id)
        ]

        # Draw trajectory tails, bounding boxes, and labels
        annotated_frame = trace_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

        # Write to output video
        out.write(annotated_frame)
        frames_processed += 1
        
        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(image_files)} frames...")

    end_time = time.time()
    
    out.release()
    print(f"Video saved to {args.output_video}")
    
    # Calculate FPS
    total_time = end_time - start_time
    fps = frames_processed / total_time
    print(f"\n--- Performance Report ---")
    print(f"Total Frames Processed: {frames_processed}")
    print(f"Total Time Elapsed: {total_time:.2f} seconds")
    print(f"Average Pipeline FPS: {fps:.2f}")

if __name__ == "__main__":
    main()
