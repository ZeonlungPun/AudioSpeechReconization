"""
Nov 24th 2026 zeonlungpun@gmail.com
pipeline for Audio Speech Recognition
Input: a .wav file
Output: csv file recording Recognition results for 2 ASR models
process:
.wav file -->  VAD model -- > 2-category (clear or unclear)  classification model
--> ASR model --> saved in CSV files
CSV files contains following information:
time stamp for start and end (VAD results)
probability for clear ,predicted category (classification  results)
Recognition results for both sense-voice and FireRedAsr2
"""
import matplotlib.pyplot as plt
import pandas as pd
from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
from fireredasr2s.fireredvad import FireRedVad, FireRedVadConfig
import librosa,torch,torchaudio,csv,os,sherpa_onnx,tempfile, Levenshtein,re
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
#----------------------setting basic parameters ----------------------------------
SR = 16000
VAD_DIR = "pretrained_models/FireRedVAD/VAD"
MAX_SPEECH_FRAME = 1000          # 每幀 10ms -> 單段最長 10 秒
max_seconds = 10
wav_dir = "./726.wav"
out_csv ="726.csv"
out_txt ="726aud.txt"
CNN_threshold= 0.3
CNN_dir = "./runs/best.pt"
ASR_MODEL_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
ASR_BASE_DIR =  "/home/zonekey/models/sherpa-onnx"
ASR_MODEL_DIR = os.path.join(ASR_BASE_DIR, ASR_MODEL_NAME)
ASR_TYPE = "aed"                                   # "aed" 或 "llm"
ASR_DIR = "pretrained_models/FireRedASR2-AED"
PUNCT = "，。？！；：、,.!?;:…"
iou_threshold = 0.45
#------------------------1,setting VAD model  -------------------------------
def load_vad():
    cfg = FireRedVadConfig(
        use_gpu=True,
        speech_threshold=0.5,
        min_speech_frame=20,
        min_silence_frame=20,
        max_speech_frame=MAX_SPEECH_FRAME,
    )
    return FireRedVad.from_pretrained(VAD_DIR, cfg)

def detect(vad, wav_path):
    """return (16k single channel audio, [(start_sec, end_sec), ...])。"""
    audio, _ = librosa.load(wav_path, sr=SR, mono=True) # (T,) float32
    result, _ = vad.detect(wav_path)
    return audio, [(float(s), float(e)) for s, e in result["timestamps"]]

#------------------------2,setting 2-category(clear or unclear)classification model-------------------------
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        #self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, mask=None):
        # x: (B, 1, n_mels, T), mask: (B, T) bool
        x = self.features(x)  # (B, 128, F', T//4)
        B, C, Fq, Tq = x.shape
        if mask is None:
            x = x.mean(dim=(2, 3))  # equal to  nn.AdaptiveAvgPool2d(1)
        else:
            m = mask.unsqueeze(1).float()  # (B, 1, T)
            # mask also need to downsample twice
            m = F.max_pool1d(m, 2, 2)  # T -->floor(T/2)
            m = F.max_pool1d(m, 2, 2)  # floor(T/2) --> floor(floor(T/2)/2)
            # in theory, floor(floor(T/2)/2) = Tq
            # protected in case not
            if m.size(-1) != Tq:
                m = F.adaptive_max_pool1d(m, Tq)  # (B,1, Tq )
            m = m.squeeze(1)  # (B, Tq)
            #  masked global Adaptive Pooling
            # (B, 128, F', T//4)* (B,1,1,T//4) --> (B,128)
            num = (x * m[:, None, None, :]).sum(dim=(2, 3))
            # number of effective time location of each sample
            denom = m.sum(-1).clamp_min(1.0).view(B, 1) * Fq  # (B,1)
            x = num / denom
        x = self.dropout(x)
        return self.fc(x).squeeze(1)

def load_model(ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = AudioCNN().to(device).eval()
    model.load_state_dict(ckpt['model'])
    return model

mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR,
            n_fft=400, win_length=400, hop_length=160,
            f_min=50, f_max= SR // 2,
            n_mels=64,
        )


@torch.no_grad()
def predict_pcm(pcm, model, threshold=0.5, device='cpu'):
    """
    Args:
        pcm:  (T,) float32
        model:  AudioCNN
        args:
        threshold:
        device:
    Returns: result dict
    """
    wav = torch.from_numpy(pcm).float().unsqueeze(0)  # (1, T)
    L = wav.size(-1)
    max_len = int(SR * max_seconds)
    if L >max_len:
        start = (L - max_len) // 2
        wav = wav[:, start:start + max_len]
    feat = mel(wav)
    feat = torch.log(feat + 1e-6)
    feat = (feat - feat.mean()) / (feat.std() + 1e-5) # (1, n_mels, T)
    #print("first shape:",feat.shape)
    #T = 1 + floor((L - n_fft) / hop_length)
    T_target = 1 + (max_len-400) // 160
    valid_T = feat.size(-1)
    if feat.size(-1) < T_target:
        feat = F.pad(feat, (0, T_target - valid_T ), value=0.0)
    # mask: (1, T_target)
    mask = torch.arange(T_target).unsqueeze(0) < valid_T
    #print("feat shape:",feat.shape)
    logit = model(feat.unsqueeze(0).to(device),mask.to(device)).item()  # (1,1,n_mels,T)
    prob = float(1.0 / (1.0 + np.exp(-logit)))
    pred = int(prob >= threshold)
    return {'prob': prob, 'label': pred,
            'label_name': ['clear', 'unclear'][pred]}

#============================================== 3,setting ASR models ==============================================
# 3.1 sense-voice
def load_sensevoice_asr(threads=None):
    threads = threads or max(1, (os.cpu_count() or 4) // 2)
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=os.path.join(ASR_MODEL_DIR, "model.int8.onnx"),
        tokens=os.path.join(ASR_MODEL_DIR, "tokens.txt"),
        num_threads=threads, use_itn=True, debug=False,language="zh")

def _group_tokens(tokens, stamps, max_secs=12.0, max_chars=40, min_ts=0.0):
    """ cut the whole output token into pieces with (start time,end time, text)
    Args:
        tokens: token sequence output by model
        stamps: relative time stamps with equal length with token
        max_secs: max second in single sentence
        max_chars:max character number  in single sentence
        min_ts: drop out the token earlier than min_ts, remove deplicate
    Returns: [(gstart, gend, text)]
    """
    # drop if empty
    if not tokens or not stamps:
        return []
    # in case tokens and stamps are not equal length
    n = min(len(tokens), len(stamps))
    # filter
    toks, ts = [], []
    for i in range(n):
        t = tokens[i]
        # not t: filter empty
        # filter special token
        if not t or t.startswith("<|") or t.startswith("<"):  # 特殊标记
            continue
        #drop out the token earlier than min_ts
        if float(stamps[i]) < min_ts:
            continue
        # filtered results
        toks.append(t)
        ts.append(float(stamps[i]))
    if not toks:
        return []
    # calculate adjacent time step
    deltas = [ts[i + 1] - ts[i] for i in range(len(ts) - 1) if ts[i + 1] > ts[i]]
    # sort and get median of time step
    step = sorted(deltas)[len(deltas) // 2] if deltas else 0.2
    # each token end time
    ends = [ts[i + 1] if i + 1 < len(ts) else ts[i] + step for i in range(len(ts))]

    groups = []
    buf, gstart, gend = [], None, None
    for i, t in enumerate(toks):
        buf.append(t)
        if gstart is None:
            gstart = ts[i]
        gend = ends[i]
        text = "".join(buf).strip()
        closed = False
        # meet puncture
        if text and text[-1] in PUNCT:
            closed = True
        # over time
        elif max_secs and (gend - gstart) >= max_secs:
            closed = True
        # over lenghth
        elif max_chars and len(text) >= max_chars:
            closed = True
        if closed:
            groups.append((gstart, gend, text))
            buf, gstart, gend = [], None, None
    if buf and "".join(buf).strip():
        groups.append((gstart, gend, "".join(buf).strip()))
    return groups

def sensevoice_predict(asr,pcm,total,pad_sec=0.3,whole_output=True):

    stream = asr.create_stream()
    pad_n = int(round(pad_sec * SR)) if pad_sec and pad_sec > 0 else 0
    if pad_n > 0:
        pcm = np.concatenate([np.zeros(pad_n, dtype=pcm.dtype), pcm])
    stream.accept_waveform(SR, pcm)
    asr.decode_stream(stream)
    result = stream.result
    txt = (result.text or "").strip()
    tokens = list(getattr(result, "tokens", None) or [])
    stamps = list(getattr(result, "timestamps", None) or [])
    # output whole paragraph
    if not tokens or not stamps or whole_output:
        return [(0.0, round(min(total, max_seconds), 2), txt)] if txt else []

    groups = _group_tokens(tokens, stamps, max_secs=max_seconds,
                           max_chars=max_seconds, min_ts=0.0)
    return [(round(gs, 2), round(min(ge, total), 2), gt)
            for gs, ge, gt in groups]

# 3.2 FireRed
def load_FireRedASR():
    asr_config = FireRedAsr2Config(
        use_gpu=True,
        use_half=True,
        beam_size=3,
        return_timestamp=False,
    )
    asr_model = FireRedAsr2.from_pretrained(ASR_TYPE, ASR_DIR, asr_config)
    return asr_model

def FireRedASR_predict(asr_model,uttid, wav_path):

    result = asr_model.transcribe(uttid,wav_path)

    return result

#==================================== 4. metrics calculation tools==============================================

def sec_to_mmss(sec):

    sec = float(sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{int(s):02d}"      # 例：01:05
def normalize(s):
    s = s.lower()
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", s)  # 去標點、空白
    return s
def evaluate_similarity(text1,text2):
    text1 ,text2 = normalize(text1),normalize(text2)
    try:
        return 1 - Levenshtein.distance(text1,text2)/max(len(text1),len(text2))
    except:
        return -1
def iou_matrix(gt, pred):
    """
    gt:   (N, 2)  [start, end]
    pred: (M, 2)  [start, end]
    return (N, M) IoU matrix
    """
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)

    #  (N, M, 2)
    a1, a2 = gt[:, 0][:, None], gt[:, 1][:, None]      # (N,1)
    b1, b2 = pred[:, 0][None, :], pred[:, 1][None, :]  # (1,M)

    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None)  # (N,M)
    union = (a2 - a1) + (b2 - b1) - inter
    return np.where(union > 0, inter / union, 0.0)

def sim_dist(csv_flies):
    # similarity distribution
    similarity = np.array([])
    for csv_name in csv_flies:
        data = pd.read_csv(csv_name, sep=',')
        similarity_data = data.loc[data.loc[:, "category"] == 'clear', "similarity"]
        similarity = np.concatenate([similarity, np.array(similarity_data).reshape(-1)], axis=0)
    plt.hist(similarity)
    plt.xlabel("similarity")
    plt.ylabel("count number")
    plt.savefig("similarity.png")

def label_sim_dist(csv_flies,txt_files,compare_model,iou_threshold=iou_threshold):
    similarity=[]
    for csv_name,txt_name in zip(csv_flies,txt_files):
        predict_data = pd.read_csv(csv_name, sep=',')
        true_data = pd.read_csv(txt_name, sep="\t", header=None)
        true_data.columns = ['begin_t', 'end_t', 'label']
        predict_data.iloc[:, 0] = predict_data.iloc[:, 0].apply(
            lambda x: int(x.split(":")[0]) * 60 + int(x.split(":")[1]))
        predict_data.iloc[:, 1] = predict_data.iloc[:, 1].apply(
            lambda x: int(x.split(":")[0]) * 60 + int(x.split(":")[1]))
        IOU_matrix = iou_matrix(predict_data.iloc[:, 0:2], true_data.iloc[:, 0:2])
        row_ind, col_ind = linear_sum_assignment(-IOU_matrix)
        keep_row, keep_col = [], []
        for (i, j) in zip(row_ind, col_ind):
            if IOU_matrix[i, j] > iou_threshold:
                keep_row.append(i)
                keep_col.append(j)
        sub_predict_data = predict_data.iloc[keep_row, :].reset_index(drop=True)
        sub_true_data = true_data.iloc[keep_col, :].reset_index(drop=True)
        sub_data = pd.concat([sub_predict_data, sub_true_data], axis=1)
        for _, row in sub_data.iterrows():
            if row.loc['category'] == 'clear':
                similarity.append(evaluate_similarity(row.loc[compare_model], row.loc['label']))
        plt.figure()
        plt.hist(similarity)
        plt.xlabel("similarity")
        plt.ylabel("count number")
        plt.title(f'IOU={iou_threshold:.2f}, {compare_model} and label similarity')
        plt.savefig(f"similarity_{compare_model}.png")

def transform2audacity(out_txt,rows):
    with open(out_txt,'w') as f:
        for row in rows:
            begin = row['begin']
            begin = int(begin.split(":")[0])*60+int(begin.split(":")[1])
            end = row['end']
            end = int(end.split(":")[0]) * 60 + int(end.split(":")[1])
            text = row['sensevoice']
            prob = row['prob']
            f.write(f"{begin}\t{end}\t{prob}:{text}\n")



#-----------------------------------------5,main process -------------------------------------
if __name__ == '__main__':
    # load all models
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vad_model = load_vad()
    audioCNN = load_model(ckpt_path=CNN_dir,device=device)
    audioCNN.eval()
    asr_sensevoice = load_sensevoice_asr()
    asr_firered = load_FireRedASR()
    # 4.1 run VAD
    audio, timestamp_list = detect(vad_model, wav_dir)
    # 4.2 classification and ASR
    results_list=[]
    tmp_dir = tempfile.mkdtemp()
    for i,(start, end) in enumerate(timestamp_list):
        segment = audio[int(start * SR): int(end * SR)]
        total = len(segment) / float(SR)
        if total < 1:  # too short
            continue
        start, end = sec_to_mmss(start), sec_to_mmss(end)
        classification_dicts = predict_pcm(segment,audioCNN, threshold=CNN_threshold, device=device)
        sensevoice_result= sensevoice_predict(asr_sensevoice,segment,total )
        seg_path = os.path.join(tmp_dir, f"seg_{i:04d}.wav")
        sf.write(seg_path, segment, SR)
        FireRedASR_result = FireRedASR_predict(asr_firered,[f"seg_{i:04d}.wav"], [seg_path])
        results_list.append((classification_dicts,sensevoice_result,FireRedASR_result,start, end))
    # 4.3 save results
    rows = []
    for results in results_list:
        start, end = results[-2],results[-1]
        category_pred,probability= results[0]['label_name'],round(results[0]['prob'],3)
        if len(results[1])!=0:
            sensevoice_text = results[1][0][2]
        else:
            sensevoice_text = " "
        FireRed_text  =  results[2][0]['text']
        sim = evaluate_similarity(sensevoice_text,FireRed_text)
        rows.append({"begin": start,"end":end,
                     "prob":probability,"category":category_pred,
                     "sensevoice":sensevoice_text,"FireRed":FireRed_text,"similarity":sim})
    # logging the info
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['begin', 'end', 'prob','category','sensevoice','FireRed','similarity'])
        w.writeheader()
        w.writerows(rows)

    transform2audacity(out_txt, rows)

    csv_flies =["705.csv","offline.csv","skywin.csv"]
    txt_files =['705.txt',"offline.txt","skywin.txt"]
    #sim_dist(csv_flies)
    #label_sim_dist(csv_flies, txt_files,compare_model='sensevoice',iou_threshold=0.7)
    #abel_sim_dist(csv_flies, txt_files, compare_model='FireRed',iou_threshold=0.7)