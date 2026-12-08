import pandas as pd
import numpy as np
from vad_asr_pipeline import predict_pcm,load_model,sec_to_mmss,sensevoice_predict,FireRedASR_predict,load_FireRedASR,load_sensevoice_asr,evaluate_similarity
import librosa,torch,os,tempfile,csv
import soundfile as sf
device = 'cuda' if torch.cuda.is_available() else 'cpu'
SR= 16000
CNN_dir = "./runs/best.pt"


def process_non_voice(non_voice_segment,
                      min_len=2.0,      # < min_len delete
                      max_len=25.0,     # > max_len splition needed
                      target= (3.0,8),      #  target length
                      min_keep= 5):    # after splitting residual less than min_keep will be deleted

    segs = []
    for start, end in zip(non_voice_segment[0].values,
                          non_voice_segment[1].values):
        L = end - start

        # 1) 太短，直接删
        if L < min_len:
            continue

        # 2) 正常范围，原样保留
        if L <= max_len:
            segs.append((start, end))
            continue

        # 3) 太长，按 target 切分
        pos = start
        while pos < end:
            target_t = np.random.randint(target[0],target[1])
            seg_end = min(pos + target_t, end)
            if seg_end - pos < min_keep:   # 剩余不足 → 删除
                break
            segs.append((pos, seg_end))
            pos = seg_end

    return pd.DataFrame(segs, columns=['start', 'end'])

def suspicious_seg_predict(pcm,sensevoice_asr,firered_asr,uttid,tmp_dir):
    total = len(pcm) / float(SR)
    sensevoice_result = sensevoice_predict(sensevoice_asr, pcm,total)
    seg_path = os.path.join(tmp_dir, uttid)
    sf.write(seg_path, pcm, SR)
    FireRedASR_result = FireRedASR_predict(firered_asr, [uttid], [seg_path])

    return sensevoice_result,FireRedASR_result


asr_sensevoice = load_sensevoice_asr()
asr_firered = load_FireRedASR()

def evaluate_CNN(txt_files,wav_files,thre=0.29):
    voice_prediction, nonvoice_prediction = [], []
    suspicious_prediction =[]
    tmp_dir = tempfile.mkdtemp()
    dropout_correct_time, false_accept_time = 0, 0
    for i,(txt_name,wav_name) in enumerate(zip(txt_files,wav_files)):
        true_data = pd.read_csv(txt_name, sep="\t", header=None)
        voice_segment = true_data.iloc[:,0:2]
        non_voice_segment = pd.DataFrame(columns=[0, 1])
        non_voice_segment[0] = true_data.iloc[0:-1, 1].values
        non_voice_segment[1] = true_data.iloc[1:, 0].values
        # drop out too long or too short segments
        non_voice_segment = process_non_voice(non_voice_segment)
        audio, _ = librosa.load(wav_name, sr=SR, mono=True)
        audioCNN = load_model(ckpt_path=CNN_dir, device=device)
        audioCNN.eval()

        for ind,row in voice_segment.iterrows():
            start_t,end_t = row.iloc[0],row.iloc[1]
            pcm = audio[int(start_t * SR): int(end_t * SR)]
            classification_dicts = predict_pcm(pcm, audioCNN, threshold=thre, device=device)
            voice_prediction.append(classification_dicts['label'])
            if classification_dicts['label'] == 1:
                dropout_correct_time+= (end_t-start_t)

        for ind,row in non_voice_segment.iterrows():
            start_t,end_t = row.iloc[0],row.iloc[1]
            pcm = audio[int(start_t * SR): int(end_t * SR)]
            if len(pcm)< 1.5* SR:
                continue
            classification_dicts = predict_pcm(pcm, audioCNN, threshold=thre, device=device)
            nonvoice_prediction.append(classification_dicts['label'])
            if classification_dicts['label'] == 0:
                false_accept_time += (end_t-start_t)
                print(f"false seg:{sec_to_mmss(start_t)}-{sec_to_mmss(end_t)}")
                uttid = f"seg_{i+ind:04d}.wav"

                sensevoice_result,FireRedASR_result = suspicious_seg_predict(pcm,asr_sensevoice,asr_firered,uttid, tmp_dir,)
                if len(sensevoice_result) != 0:
                    sensevoice_text = sensevoice_result[0][2]
                else:
                    sensevoice_text = " "
                FireRed_text = FireRedASR_result[0]['text']
                sim = evaluate_similarity(sensevoice_text, FireRed_text)
                suspicious_prediction.append({"start":sec_to_mmss(start_t),"end":sec_to_mmss(end_t),"sensevoice":sensevoice_text,"FireRed":FireRed_text,"similarity":sim})

    # precision = TP / (TP+FP)  recall = TP / (TP+FN)
    precision =  np.sum(np.array(voice_prediction) == 0) / (np.sum(np.array(voice_prediction) == 0)+np.sum(np.array(nonvoice_prediction) == 0) )
    recall  =  np.sum(np.array(voice_prediction) == 0) / len(voice_prediction)
    return precision, recall, voice_prediction,nonvoice_prediction,dropout_correct_time,false_accept_time,suspicious_prediction


txt_files=['705.txt']
wav_files=['705.wav']
out_csv = "suspicious.csv"
precision, recall, voice_prediction,nonvoice_prediction,dropout_correct_time,false_accept_time,suspicious_prediction = evaluate_CNN(txt_files,wav_files,thre=0.3)
nonvoice_acc= np.sum(np.array(nonvoice_prediction) == 1) / len(nonvoice_prediction)
print(precision)
print(recall)
print(dropout_correct_time)
print(false_accept_time)
with open(out_csv, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['start', 'end', 'sensevoice', 'FireRed',"similarity"])
    w.writeheader()
    w.writerows(suspicious_prediction)