from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def get_model(train=False):
    if not train:
        return YOLO("road_signs/weights/best.pt")

    m = YOLO("yolo11n-seg.pt")
    m.train(
        data="sign_dataset_yolo_seg/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        patience=15,
        name="road_signs",
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=42,
        deterministic=True,
        val=True,
        plots=True,
        save=True,
        exist_ok=True,
    )

    return m


def test_model(m):
    result = m.val(data="sign_dataset_yolo_seg/data.yaml")

    print(f"Precision = {result.box.mp}, Recall = {result.box.mr}")
    print(f"mAP50 = {result.box.map50}, mAP50-95 = {result.box.map}")


def load_gt_masks(label_path, h, w):
    masks = []
    with label_path.open() as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            xs = np.array([float(parts[i]) * w for i in range(1, len(parts), 2)], dtype=np.float32)
            ys = np.array([float(parts[i]) * h for i in range(2, len(parts), 2)], dtype=np.float32)
            pts = np.stack([xs, ys], axis=1).astype(np.int32)

            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [pts], 1)
            masks.append(m)

    return masks


def mask_iou(mask1, mask2):
    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return inter / union if union > 0 else 0


def test_model_iou(m):
    per_image_iou = []
    image_paths = sorted(Path('sign_dataset_yolo_seg/val/images').glob('*.jpg'))

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        label_path = Path('sign_dataset_yolo_seg/val/labels') / f"{img_path.stem}.txt"
        gt_masks = load_gt_masks(label_path, h, w)

        result = m.predict(img_path, verbose=False)

        pred_masks = []
        if result[0].masks is not None:
            for mask in result[0].masks.data:
                msk = mask.cpu().numpy()
                msk = cv2.resize(msk, (w, h), interpolation=cv2.INTER_LINEAR)
                msk = (msk > 0.5).astype(np.uint8)
                pred_masks.append(msk)

        if not gt_masks or not pred_masks:
            per_image_iou.append(0.0)
            continue

        best_ious = []
        for gm in gt_masks:
            best_iou = max([mask_iou(gm, pm) for pm in pred_masks], default=0.0)
            best_ious.append(best_iou)

        per_image_iou.append(np.mean(best_ious))

    n_images = len(per_image_iou)
    pct_50 = 100 * sum(1 for iou in per_image_iou if iou >= 0.5) / n_images
    pct_75 = 100 * sum(1 for iou in per_image_iou if iou >= 0.75) / n_images
    pct_90 = 100 * sum(1 for iou in per_image_iou if iou >= 0.9) / n_images

    print(f"IoU >= 0.50: {pct_50:.1f}% IoU >= 0.75: {pct_75:.1f}% IoU >= 0.90: {pct_90:.1f}%")


def test_video(m):
    m.track(
        source="photos/IMG_2156.MOV",
        tracker='botsort.yaml',
        show=True,
        save=True,
    )


def test(m):
    cap = cv2.VideoCapture('photos/IMG_2151.MOV')

    all_track_ids = set()
    id_appearances = {}
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 'bytetrack.yaml', 'botsort.yaml'
        results = m.track(frame, persist=True, verbose=False, tracker='bytetrack.yaml')
        # 19 - 14
        # 19 - 14
        if results[0].boxes.id is not None:
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for tid in track_ids:
                all_track_ids.add(tid)
                if tid not in id_appearances:
                    id_appearances[tid] = [frame_count, frame_count]
                else:
                    id_appearances[tid][1] = frame_count

        frame_count += 1

    cap.release()

    print(f"Всего уникальных ID: {len(all_track_ids)}")
    print(f"ID, которые появлялись несколько раз: {len([v for v in id_appearances.values() if v[1] - v[0] > 1])}")


if __name__ == '__main__':
    model = get_model(train=False)

    # test_model(model)
    # test_model_iou(model)  # IoU >= 0.50: 70.9% IoU >= 0.75: 7.9% IoU >= 0.90: 0.0%
    #test_video(model)
    test(model)
