"""
precompute_mel_latentsync.py
audio.wav → mel_latentsync.npy [80, T]
LatentSync/Wav2Lip 방식 mel 전처리 (16 kHz 입력)
설정값 출처: https://github.com/bytedance/LatentSync/blob/main/configs/audio.yaml
"""

import numpy as np
import soundfile as sf
import librosa
import librosa.filters
from scipy import signal as scipy_signal
from pathlib import Path
from tqdm import tqdm
import logging
import argparse

SR=16000; N_FFT=800; HOP=200; WIN=800
FMIN=55; FMAX=7600; N_MELS=80
MIN_DB=-100; REF_DB=20; MAX_ABS=4.0


def compute_mel(wav_path):
    wav, _ = sf.read(str(wav_path))
    if wav.ndim > 1:
        wav = wav[:, 0]
    wav = scipy_signal.lfilter([1, -0.97], [1], wav.astype(np.float32))
    D = librosa.stft(y=wav, n_fft=N_FFT, hop_length=HOP, win_length=WIN)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    S = np.dot(mel_basis, np.abs(D))
    min_level = np.exp(MIN_DB / 20 * np.log(10))
    S = 20 * np.log10(np.maximum(min_level, S)) - REF_DB
    S = np.clip((2*MAX_ABS)*((S-MIN_DB)/(-MIN_DB))-MAX_ABS, -MAX_ABS, MAX_ABS)
    return S.astype(np.float32)  # [80, T]


def main(args):
    processed_dir = Path(args.processed_dir)
    log_path      = Path(args.log)

    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger()

    videos = sorted([d for d in processed_dir.iterdir() if d.is_dir()])
    log.info(f"총 {len(videos)}개 비디오")

    skip = done = error = 0
    for vi, video_dir in enumerate(videos):
        wav_path   = video_dir / "audio.wav"
        save_path  = video_dir / "mel_latentsync.npy"

        if not wav_path.exists():
            log.info(f"[{vi+1}/{len(videos)}] {video_dir.name}: SKIP (no wav)")
            skip += 1
            continue

        if save_path.exists() and not args.overwrite:
            skip += 1
            continue

        try:
            mel = compute_mel(wav_path)
            np.save(str(save_path), mel)
            log.info(f"[{vi+1}/{len(videos)}] {video_dir.name}: done shape={mel.shape}")
            done += 1
        except Exception as e:
            log.error(f"[{vi+1}/{len(videos)}] {video_dir.name}: ERROR {e}")
            error += 1

    log.info(f"완료: done={done} skip={skip} error={error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_dir", default="data/HDTF/processed")
    parser.add_argument("--log",           default="precompute_mel.log")
    parser.add_argument("--overwrite",     action="store_true")
    args = parser.parse_args()
    main(args)
