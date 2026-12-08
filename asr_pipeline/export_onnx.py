import argparse
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, mask=None):
        # x: (B, 1, n_mels, T), mask: (B, T) bool
        x = self.features(x) # (B, 128, F', T//4)
        B, C, Fq, Tq = x.shape
        if mask is None:
            x = x.mean(dim=(2,3)) # equal to  nn.AdaptiveAvgPool2d(1)
        else:
            m = mask.unsqueeze(1).float()  # (B, 1, T)
            # mask also need to downsample twice
            m = F.max_pool1d(m, 2, 2) #T -->floor(T/2)
            m = F.max_pool1d(m, 2, 2) # floor(T/2) --> floor(floor(T/2)/2)
            # in theory, floor(floor(T/2)/2) = Tq
            # protected in case not
            if m.size(-1) != Tq:
                m = F.adaptive_max_pool1d(m, Tq) # (B,1, Tq )
            m = m.squeeze(1)  # (B, Tq)
            #  masked global Adaptive Pooling
            # (B, 128, F', T//4)* (B,1,1,T//4) --> (B,128)
            num = (x * m[:, None, None, :]).sum(dim=(2, 3))
            # number of effective time location of each sample
            denom = m.sum(-1).clamp_min(1.0).view(B, 1) * Fq # (B,1)
            x = num / denom
        x = self.dropout(x)
        return self.fc(x).squeeze(1)


def main():


    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/best1203.pt", help="best.pt 路徑")
    parser.add_argument(
      "--out", default="runs/audio_cnn.onnx", help="輸出 .onnx 路徑"
    )
    parser.add_argument("--n_mels", type=int, default=64)
    parser.add_argument(
      "--time_frames", type=int, default=998, help="4秒/16kHz/hop160 約 401 幀"
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    device = torch.device("cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model = AudioCNN().to(device)
    model.load_state_dict(state_dict)
    model.eval()  # 務必切換至 eval()，固定 BatchNorm 與 Dropout

    # 輸入形狀：(batch, channel=1, n_mels, time_frames)
    dummy_input = torch.randn(
      1, 1, args.n_mels, args.time_frames, dtype=torch.float32
    )
    dummy_mask = torch.ones(1, args.time_frames, dtype=torch.float32)  #  (batch,  time_frames) 2D

    torch.onnx.export(
      model,
      (dummy_input, dummy_mask),
      args.out,
      export_params=True,
      opset_version=args.opset,
      do_constant_folding=True,
      input_names=["mel_feat", "mask"],
      output_names=["logits"],
    )

    # 1. 檢查 ONNX 模型結構
    onnx_model = onnx.load(args.out)
    onnx.checker.check_model(onnx_model)

    # 2. 比對 PyTorch 與 ONNX Runtime 的輸出（logits）
    with torch.no_grad():
        pt_logits = model(dummy_input,dummy_mask).numpy()

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(
        ["logits"],
        {"mel_feat": dummy_input.numpy(), "mask": dummy_mask.numpy()},
    )[0]

    max_diff = np.max(np.abs(pt_logits - ort_logits))
    print(f"Exported to: {args.out}")
    print(f"Output shape: {ort_logits.shape}, Max logit diff: {max_diff:.2e}")

    from compare import mel_spectrogram_numpy
    import librosa
    sample_rate = 16000
    n_mels = 64
    max_seconds = 10
    test_wav_dir = "./segments/test/clear/test6_0000_2.97_3.58.wav"
    audio, _ = librosa.load(test_wav_dir, sr=sample_rate, mono=True)
    max_len = int(sample_rate * max_seconds)
    L = len(audio)
    if L > max_len:
        start = (L - max_len) // 2
        audio = audio[start:start + max_len]
    feat_np = mel_spectrogram_numpy(
      audio,
      sample_rate=sample_rate,
      n_fft=400,
      win_length=400,
      hop_length=160,
      f_min=50,
      f_max=sample_rate // 2,
      n_mels=n_mels,
      center=True,
    )
    T_target = 1 + (max_len - 400) // 160
    valid_T = feat_np.shape[-1]

    if valid_T < T_target:
        feat_np = np.pad(
        feat_np,
        ((0, 0), (0, T_target - valid_T)),
        mode="constant",
        constant_values=0.0,
    )

    mask_np = np.zeros((1, T_target), dtype=np.float32)
    mask_np[0, :valid_T] = 1
    feat_np = np.reshape(feat_np,(1,1,feat_np.shape[0],feat_np.shape[1])).astype(np.float32)  # (1, 1, n_mels, T)
    ort_logits = sess.run(
        ["logits"],
        {"mel_feat": feat_np, "mask": mask_np},
    )[0]
    print(ort_logits)

if __name__ == "__main__":
  main()