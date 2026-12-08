"""
對 ./wav_data 裡的每個 wav 做 VAD，把切出來的語音片段保存下來。

輸出結構：
    segments/
      <錄音名>/
        <錄音名>_0000_12.34_18.90.wav     # 序號_起點秒_終點秒
        ...
        segments.csv                      # 每段的序號、起止時間、時長、文件名

用法：
    python save_vad_segments.py
    python save_vad_segments.py --wav-dir ./wav_data --out-dir ./segments
    python save_vad_segments.py --format pcm      # 保存為不帶文件頭的原始 PCM（16k、單聲道、int16 小端）

依賴：pip install librosa soundfile numpy
"""
import os
import csv
import glob
import shutil
import argparse
import tempfile

import numpy as np
import librosa
import soundfile as sf

from fireredasr2s.fireredvad import FireRedVad, FireRedVadConfig

SR = 16000
VAD_DIR = "pretrained_models/FireRedVAD/VAD"
MAX_SPEECH_FRAME = 2500          # 每幀 10ms -> 單段最長 25 秒


def load_vad():
    cfg = FireRedVadConfig(
        use_gpu=True,
        speech_threshold=0.4,
        min_speech_frame=20,
        min_silence_frame=20,
        max_speech_frame=MAX_SPEECH_FRAME,
    )
    return FireRedVad.from_pretrained(VAD_DIR, cfg)


def detect(vad, wav_path, tmp_dir):
    """返回 (16k 單聲道音頻, [(start_sec, end_sec), ...])。"""
    audio, _ = librosa.load(wav_path, sr=SR, mono=True)  # (T,) float32
    info = sf.info(wav_path)
    path = wav_path
    if info.samplerate != SR or info.channels != 1:       # VAD 需要 16k 單聲道
        path = os.path.join(tmp_dir, "vad_input.wav")
        sf.write(path, audio, SR)
    result, _ = vad.detect(path)
    return audio, [(float(s), float(e)) for s, e in result["timestamps"]]


def save_segment(path, seg, fmt):
    if fmt == "wav":
        sf.write(path, seg, SR, subtype="PCM_16")          # 16-bit PCM 的 wav
    else:
        pcm = np.clip(seg, -1.0, 1.0)
        (pcm * 32767).astype("<i2").tofile(path)           # 原始 PCM，無文件頭


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default="./wav_data")
    ap.add_argument("--out-dir", default="./segments")
    ap.add_argument("--format", choices=["wav", "pcm"], default="wav")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.wav_dir, "*.wav")))
    if not files:
        raise SystemExit(f"{args.wav_dir} 下沒有 wav 文件")

    vad = load_vad()
    ext = args.format
    total_segs, total_sec = 0, 0.0

    for wav in files:
        stem = os.path.splitext(os.path.basename(wav))[0]
        out_dir = os.path.join(args.out_dir, stem)
        os.makedirs(out_dir, exist_ok=True)

        tmp = tempfile.mkdtemp()
        try:
            audio, timestamps = detect(vad, wav, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        rows = []
        for i, (s, e) in enumerate(timestamps):
            seg = audio[int(s * SR): int(e * SR)]
            if len(seg) == 0:
                continue
            name = f"{stem}_{i:04d}_{s:.2f}_{e:.2f}.{ext}"
            save_segment(os.path.join(out_dir, name), seg, args.format)
            rows.append([i, f"{s:.2f}", f"{e:.2f}", f"{e - s:.2f}", name])

        with open(os.path.join(out_dir, "segments.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["index", "start", "end", "duration", "file"])
            w.writerows(rows)

        dur = sum(float(r[3]) for r in rows)
        total_segs += len(rows)
        total_sec += dur
        print(f"{stem}: {len(rows)} 段，語音共 {dur:.0f}s / 錄音 {len(audio) / SR:.0f}s")

    print(f"\n完成：{len(files)} 個錄音，{total_segs} 段，語音共 {total_sec:.0f}s，輸出在 {args.out_dir}/")


if __name__ == "__main__":
    main()
