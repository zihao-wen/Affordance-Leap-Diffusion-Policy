import argparse
import glob
import json
import os
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Open-Vocabulary Object Detection via YOLO-World"
    )
    parser.add_argument("--data_dir", type=str, default="./data/dexycb_035_power_drill")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--prompt", type=str, default="power drill")
    args = parser.parse_args()

    model = YOLO("yolov8m-worldv2.pt")
    model.set_classes([args.prompt])
    print(f"[INFO] Prompt: {args.prompt} | Data: {args.data_dir}")

    frame_paths = sorted(glob.glob(os.path.join(args.data_dir, "frame_*.jpg")))
    assert len(frame_paths) == 30, f"Expected 30 frames, found {len(frame_paths)}"

    object_bboxes = []
    last_valid_box = None

    for idx, frame_path in enumerate(frame_paths):
        img_bgr = cv2.imread(frame_path)
        results = model.predict(img_bgr, conf=0.15, iou=0.45, verbose=False)[0]

        detected_box, highest_conf = None, -1.0
        for box in results.boxes:
            conf_val = float(box.conf.item())
            if conf_val > highest_conf:
                highest_conf = conf_val
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                detected_box = [round(float(c), 1) for c in xyxy]

        if detected_box is not None:
            last_valid_box = detected_box
        elif last_valid_box is not None:
            detected_box = last_valid_box

        object_bboxes.append(detected_box)
        if (idx + 1) % 10 == 0 or idx == 29:
            print(f"  --> Frame [{idx+1:02d}/30]: BBox={detected_box} (Conf: {highest_conf:.2f})")

    os.makedirs(args.results_dir, exist_ok=True)
    output_path = os.path.join(args.results_dir, "detected_object_bboxes.json")
    with open(output_path, "w") as f:
        json.dump(object_bboxes, f, indent=2)
    print(f"[SUCCESS] Object BBoxes saved to: {output_path}")


if __name__ == "__main__":
    main()