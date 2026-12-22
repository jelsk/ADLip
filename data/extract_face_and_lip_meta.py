"""
extract_face_and_lip_meta.py

원본 비디오 + frame_indices.npy → face_frames/ + lip_meta.npy

lip_meta.npy shape: [N, 6], dtype=int32
    [valid, frame_idx, x1, y1, x2, y2]
    - valid: 1=성공, 0=실패
    - bbox: face_frames 256x256 기준 좌표
    - 실패 시: valid=0, bbox=-1

실행:
    python data/extract_face_and_lip_meta.py
    python data/extract_face_and_lip_meta.py --overwrite
"""

import argparse
import cv2
import math
import numpy as np
import mediapipe as mp
import shutil
import logging
from pathlib import Path
from tqdm import tqdm

FACE_SIZE = 256
PAD = 10

LIP_LANDMARKS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146
]
LEFT_EYE  = 33
RIGHT_EYE = 263


def setup_logger(log_path):
    logger = logging.getLogger("extract")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def process_video(video_path, processed_dir, overwrite=False, rotation="original"):
    video_name = Path(video_path).stem
    save_dir   = Path(processed_dir) / video_name
    face_dir   = save_dir / "face_frames"
    meta_path  = save_dir / "lip_meta.npy"

    if not save_dir.exists():
        return 0, 0, "no_processed_dir"

    indices_path = save_dir / "frame_indices.npy"
    if not indices_path.exists():
        return 0, 0, "no_frame_indices"

    if not overwrite and face_dir.exists() and meta_path.exists():
        existing = len(list(face_dir.glob("*.png")))
        if existing > 0:
            return existing, 0, "skip"

    if face_dir.exists():
        shutil.rmtree(face_dir)
    face_dir.mkdir(parents=True, exist_ok=True)

    frame_indices = np.load(str(indices_path))
    N = len(frame_indices)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    cap = cv2.VideoCapture(str(video_path))
    h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    lip_meta = np.zeros((N, 6), dtype=np.int32)
    saved = fail = 0

    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frame = cap.read()

        def save_fail():
            lip_meta[i] = [0, int(frame_idx), -1, -1, -1, -1]
            cv2.imwrite(
                str(face_dir / f"{i:05d}.png"),
                np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
            )

        if not ret:
            save_fail(); fail += 1; continue

        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            save_fail(); fail += 1; continue

        lm = result.multi_face_landmarks[0].landmark

        # 눈 기준 affine. original은 연구 당시 코드로 기울기가 두 배가 되고,
        # corrected는 data/preprocess.py와 같은 방향으로 수평을 맞춘다.
        lx = int(lm[LEFT_EYE].x * w_orig)
        ly = int(lm[LEFT_EYE].y * h_orig)
        rx = int(lm[RIGHT_EYE].x * w_orig)
        ry = int(lm[RIGHT_EYE].y * h_orig)
        angle = math.degrees(math.atan2(ry - ly, rx - lx))
        M = cv2.getRotationMatrix2D((w_orig // 2, h_orig // 2),
                                    -angle if rotation == "original" else angle, 1.0)
        aligned = cv2.warpAffine(frame, M, (w_orig, h_orig), flags=cv2.INTER_LINEAR)

        # aligned에서 face mesh 다시
        result2 = face_mesh.process(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
        if not result2.multi_face_landmarks:
            save_fail(); fail += 1; continue

        lm2 = result2.multi_face_landmarks[0].landmark

        # 얼굴 bbox
        face_xs = [int(lm2[j].x * w_orig) for j in range(len(lm2))]
        face_ys = [int(lm2[j].y * h_orig) for j in range(len(lm2))]
        fx1 = max(0, min(face_xs))
        fy1 = max(0, min(face_ys))
        fx2 = min(w_orig, max(face_xs))
        fy2 = min(h_orig, max(face_ys))

        face_crop = aligned[fy1:fy2, fx1:fx2]
        if face_crop.size == 0:
            save_fail(); fail += 1; continue

        face_resized = cv2.resize(face_crop, (FACE_SIZE, FACE_SIZE))

        # lip bbox (256x256 기준)
        sx = FACE_SIZE / (fx2 - fx1) if (fx2 - fx1) > 0 else 1
        sy = FACE_SIZE / (fy2 - fy1) if (fy2 - fy1) > 0 else 1

        lip_xs = [int((int(lm2[j].x * w_orig) - fx1) * sx) for j in LIP_LANDMARKS]
        lip_ys = [int((int(lm2[j].y * h_orig) - fy1) * sy) for j in LIP_LANDMARKS]

        x1 = max(0, min(lip_xs) - PAD)
        x2 = min(FACE_SIZE, max(lip_xs) + PAD)
        y1 = max(0, min(lip_ys) - PAD)
        y2 = min(FACE_SIZE, max(lip_ys) + PAD)

        cv2.imwrite(str(face_dir / f"{i:05d}.png"), face_resized)
        lip_meta[i] = [1, int(frame_idx), x1, y1, x2, y2]
        saved += 1

    cap.release()
    face_mesh.close()
    np.save(str(meta_path), lip_meta)

    return saved, fail, "done"


def main(args):
    video_dir     = Path(args.video_dir)
    processed_dir = Path(args.processed_dir)
    log_path      = args.log

    logger = setup_logger(log_path)
    logger.info(f"시작: video_dir={video_dir} overwrite={args.overwrite}")

    videos = sorted(video_dir.glob("*.mp4"))
    logger.info(f"총 {len(videos)}개 비디오")

    total_saved = total_fail = skip = error = 0

    for vi, video_path in enumerate(videos):
        video_name = video_path.stem
        try:
            saved, fail, status = process_video(
                video_path, processed_dir, args.overwrite, args.rotation
            )
            if status == "skip":
                skip += 1
                logger.info(f"[{vi+1}/{len(videos)}] {video_name}: SKIP")
            else:
                total_saved += saved
                total_fail  += fail
                logger.info(
                    f"[{vi+1}/{len(videos)}] {video_name}: "
                    f"saved={saved} fail={fail} status={status}"
                )
        except Exception as e:
            error += 1
            logger.error(f"[{vi+1}/{len(videos)}] {video_name}: ERROR {e}")

    logger.info(
        f"완료: saved={total_saved} fail={total_fail} "
        f"skip={skip} error={error}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir",     default="data/HDTF/videos")
    parser.add_argument("--processed_dir", default="data/HDTF/processed")
    parser.add_argument("--log",           default="extract_face_lip.log")
    parser.add_argument("--rotation",      choices=["original", "corrected"], default="original")
    parser.add_argument("--overwrite",     action="store_true")
    args = parser.parse_args()
    main(args)
