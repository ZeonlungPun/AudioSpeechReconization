"""
    segment/
        train/clear/*.wav  train/unclear/*.wav
        val/clear/*.wav    val/unclear/*.wav
        test/clear/*.wav   test/unclear/*.wav

注意: sorted(['clear','unclear']) -> clear=0, unclear=1
"""
import os,csv
import glob
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader,WeightedRandomSampler
from sklearn.metrics import f1_score, roc_auc_score
HAS_SK = True



# ---------------------------------------------------------------- Dataset ----------------------------------------------------------------
class AudioDataset(Dataset):
    def __init__(self, root, sample_rate=16000, n_mels=64,
                 max_seconds=4.0, train=False,noise_prob=0.4):
        self.sample_rate = sample_rate
        self.max_len = int(sample_rate * max_seconds)
        self.train = train
        self.noise_prob = noise_prob
        self.gain_clip_prob = 0
        self.soft_clip_prob = 0
        self.gain_range = (1.0, 5.0)
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400, win_length=400, hop_length=160,
            f_min=50, f_max=sample_rate // 2,
            n_mels=n_mels,
        )

        classes = sorted([d for d in os.listdir(root)
                          if os.path.isdir(os.path.join(root, d))])
        self.classes = classes
        self.files, self.labels = [], []
        for idx, c in enumerate(classes):
            for p in glob.glob(os.path.join(root, c, '*.wav')):
                self.files.append(p)
                self.labels.append(idx)
        if not self.files:
            raise RuntimeError(f'{root} can not fine .wav 文件')
        print(f'[dataset] {root}: {len(self.files)} files, classes={classes}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path, label = self.files[idx], self.labels[idx]

        wav, sr = torchaudio.load(path)
        if wav.dim() == 2 and wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        if self.train and self.noise_prob > random.random():
            wav = self._add_noise(wav)
        # if self.train and self.gain_clip_prob > random.random():
        #     wav = self._add_gain_clipping(wav, gain_range=self.gain_range)
        # elif self.train and self.soft_clip_prob > random.random():
        #     wav = self._soft_clip(wav)

        L = wav.size(-1)
        if L > self.max_len:
            if self.train:
                start = random.randint(0, L - self.max_len)
            else:
                start = (L - self.max_len) // 2
            wav = wav[:, start:start + self.max_len]

        feat = self.mel(wav)
        feat = torch.log(feat + 1e-6)
        feat = (feat - feat.mean()) / (feat.std() + 1e-5)
        return feat, label

    def _add_noise(self, wav, snr_range=(5, 20)):
        #隨機取一個SNR
        snr_db = random.uniform(*snr_range)
        # 信號功率
        sig_power = wav.pow(2).mean()
        # SNR = 10*log10(sig_power / noise_power)
        noise_power = sig_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(wav) * noise_power.sqrt()
        return wav + noise

    def _add_gain_clipping(self, wav, gain_range=(1.0, 8.0), clip_thresh=1.0):
        g = random.uniform(*gain_range)
        wav = wav * g
        # 硬削波，模擬 ADC / 設備前端過載
        wav = torch.clamp(wav, -clip_thresh, clip_thresh)
        return wav

    def _soft_clip(self, wav, drive_range=(1.0, 5.0)):
        drive = random.uniform(*drive_range)
        return torch.tanh(drive * wav) / torch.tanh(torch.tensor(drive))


def collate_fn(batch):
    feats, labels = zip(*batch)
    lengths = torch.tensor([f.size(-1) for f in feats])
    max_t = lengths.max().item()
    out = []
    for f in feats:
        if f.size(-1) < max_t:
            f = F.pad(f, (0, max_t - f.size(-1)), value=0)
        out.append(f)
    mask = torch.arange(max_t).unsqueeze(0) < lengths.unsqueeze(1)
    return torch.stack(out, 0),mask, torch.tensor(labels, dtype=torch.float32)


# ---------------------------------------------------------------- Model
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


# ---------------------------------------------------------------- Loop
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for x,mask, y in loader:
        x, mask, y = x.to(device),mask.to(device) ,y.to(device)

        optimizer.zero_grad()
        logits = model(x,mask)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        tot_loss += loss.item() * x.size(0)
        correct += ((torch.sigmoid(logits) > 0.5).float() == y).sum().item()
        n += x.size(0)
    return tot_loss / n, correct / n


def confusion_metrics(y_true, y_pred):
    """y_true, y_pred: 0/1 numpy array, 1 正(unclear)"""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    return tp, tn, fp, fn, precision, recall


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5):
    model.eval()
    tot_loss, n = 0.0, 0
    y_true, y_prob = [], []
    for x,mask, y in loader:
        x,mask, y = x.to(device),mask.to(device) ,y.to(device)
        logits = model(x,mask)
        loss = criterion(logits, y)
        tot_loss += loss.item() * x.size(0)
        n += x.size(0)
        y_prob.append(torch.sigmoid(logits).cpu())
        y_true.append(y.cpu())
    y_true = torch.cat(y_true).numpy()
    y_prob = torch.cat(y_prob).numpy()
    # 可變化閾值
    y_pred = (y_prob >= threshold).astype(int)

    acc = float((y_pred == y_true).mean())
    tp, tn, fp, fn, precision, recall = confusion_metrics(y_true, y_pred)
    metrics = {
        'loss': tot_loss / n, 'acc': acc,
        'precision': precision, 'recall': recall,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'threshold': threshold,
    }
    if HAS_SK:
        metrics['f1'] = float(f1_score(y_true, y_pred, zero_division=0))
        if len(np.unique(y_true)) > 1:
            metrics['auc'] = float(roc_auc_score(y_true, y_prob))
    return metrics

@torch.no_grad()
def get_probs(model, loader, device):
    """return val/test set (y_true, y_prob), providing for threshold search"""
    model.eval()
    ys, ps = [], []
    for x,mask, y in loader:
        x = x.to(device)
        mask = mask.to(device)
        ps.append(torch.sigmoid(model(x,mask)).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def find_best_threshold(y_true, y_prob, mode='f1', min_precision=0.9):
    """在 0.05~0.95 上扫阈值,返回 (best_t, best_metrics)"""
    best_t, best_v, best_p, best_r = 0.5, -1.0, 0.0, 0.0
    for t in np.arange(0.05, 0.951, 0.01):
        pred = (y_prob >= t).astype(int)
        _, _, _, _, p, r = confusion_metrics(y_true, pred)
        if mode == 'f1':
            v = 2 * p * r / (p + r) if (p + r) else 0.0
        elif mode == 'recall@minP':
            v = r if p >= min_precision else -1.0
        else:
            v = p
        if v > best_v:
            best_t, best_v, best_p, best_r = t, v, p, r
    return best_t, {'precision': best_p, 'recall': best_r, 'score': best_v}

@torch.no_grad()
def dump_test_errors(model, dataset, device, threshold, out_csv='test_errors.csv'):
    model.eval()
    rows = []
    for i in range(len(dataset)):
        feat,label = dataset[i]
        T = feat.size(-1)
        mask = torch.ones(1, T, dtype=torch.bool, device=device)  # (1, T) 全 True
        logit = model(feat.unsqueeze(0).to(device),mask.to(device)).item()
        prob = 1 / (1 + np.exp(-logit))
        pred = int(prob >= threshold)
        if pred != label:
            rows.append({'file': dataset.files[i], 'true': dataset.classes[label],
                         'pred': dataset.classes[pred], 'prob': round(prob, 4)})
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'true', 'pred', 'prob'])
        w.writeheader(); w.writerows(rows)
    print(f'dumped {len(rows)} errors -> {out_csv}')
# ---------------------------------------------------------------- Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='segment')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--sample_rate', type=int, default=16000)
    ap.add_argument('--n_mels', type=int, default=64)
    ap.add_argument('--max_seconds', type=float, default=4.0)
    ap.add_argument('--num_workers', type=int, default=2)
    ap.add_argument('--out', default='runs')
    ap.add_argument('--model_root',type=str,default='')
    ap.add_argument('--balance_sampler',type=bool,default= True)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    train_ds = AudioDataset(os.path.join(args.data_root, 'train'),
                            args.sample_rate, args.n_mels, args.max_seconds, train=True)
    val_ds   = AudioDataset(os.path.join(args.data_root, 'val'),
                            args.sample_rate, args.n_mels, args.max_seconds, train=False)
    test_ds  = AudioDataset(os.path.join(args.data_root, 'test'),
                            args.sample_rate, args.n_mels, args.max_seconds, train=False)
    # aim to solve out class imbalance
    if args.balance_sampler:
        counts = np.bincount(train_ds.labels)
        w = 1.0 / counts[train_ds.labels]
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate_fn,
                              drop_last=True, pin_memory=True,sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, collate_fn=collate_fn,
                                  drop_last=True, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate_fn)

    model = AudioCNN().to(device)
    if len(args.model_root)!=0:
        ckpt = torch.load(args.model_root, map_location=device)
        model.load_state_dict(ckpt['model'])

#deal with class unbalance
    #n_clear = sum(1 for l in train_ds.labels if l == 0)
    #n_unclear = sum(1 for l in train_ds.labels if l == 1)
    #pos_weight = torch.tensor([ (n_clear / n_unclear) *0.4])
    #criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, 'best.pt')
    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        msg = (f'epoch {epoch:3d}/{args.epochs} | '
               f'train loss {tr_loss:.4f} acc {tr_acc:.4f} | '
               f'val loss {val["loss"]:.4f} acc {val["acc"]:.4f} '
               f'P {val["precision"]:.4f} R {val["recall"]:.4f}')
        if 'f1' in val:  msg += f' F1 {val["f1"]:.4f}'
        if 'auc' in val: msg += f' AUC {val["auc"]:.4f}'
        print(msg)

        if val['f1'] > best_f1:
            best_f1 = val['f1']
            torch.save({'model': model.state_dict(),
                        'classes': train_ds.classes,
                        'args': vars(args)}, best_path)
            print(f'  -> save best (val acc={best_f1:.4f})')

    # ---- test
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt['model'])

    # ---- 在 VAL 上扫阈值
    y_val, p_val = get_probs(model, val_loader, device)
    print('\n===== Threshold sweep on VAL =====')
    print('  t     P       R       F1')
    for t in np.arange(0.1, 0.91, 0.1):
        pred = (p_val >= t).astype(int)
        _, _, _, _, p, r = confusion_metrics(y_val, pred)
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        print(f'{t:4.1f}  {p:.3f}   {r:.3f}   {f1:.3f}')

    best_t, info = find_best_threshold(y_val, p_val, mode='f1')
    # best_t, info = find_best_threshold(y_val, p_val, mode='recall@minP', min_precision=0.9)
    print(f'\nselected threshold = {best_t:.2f}  '
          f'(val P={info["precision"]:.3f}, R={info["recall"]:.3f})')

    # ---- evaluate on test set
    test = evaluate(model, test_loader, criterion, device, threshold=best_t)
    print('\n===== TEST =====')
    print(f'classes: {ckpt["classes"]}  (正=index 1), threshold={best_t:.2f}')
    for k in ('loss', 'acc', 'precision', 'recall', 'f1', 'auc'):
        if k in test:
            print(f'{k:>9s}: {test[k]:.4f}')
    print('confusion matrix (rows=true, cols=pred):')
    print('            pred=clear  pred=unclear')
    print(f'  true=clear      {test["tn"]:5d}       {test["fp"]:5d}')
    print(f'true=unclear      {test["fn"]:5d}       {test["tp"]:5d}')
    dump_test_errors(model, test_ds, device, best_t)
    dump_test_errors(model, val_ds, device, best_t, 'val_errors.csv')
    #dump_test_errors(model, train_ds, device, best_t, 'train_errors.csv')

if __name__ == '__main__':
    print("GPU available",torch.cuda.is_available())
    print("GPU name",torch.cuda.get_device_name(0))
    main()