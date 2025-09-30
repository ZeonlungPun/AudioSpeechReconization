import torch
from process_data import load_metadata,load_sample,load_tokenizer
from model import TransformerASRCTC
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def asr(model,tokenizer,audio_features):
    model.eval()
    audio_features=audio_features.unsqueeze(0).to(device)
    audio_pad_mask=torch.zeros(audio_features.size(0),audio_features.size(1)).bool().to(device)
    out=model(audio_features,audio_pad_mask)
    token_ids=torch.argmax(out,dim=-1).tolist()
    text=tokenizer.decode(token_ids[0])
    return text

if __name__ == '__main__':
    test_metas = load_metadata('./test.txt')
    sample = load_sample(test_metas[1])
    print(f'Path:{test_metas[1]}')
    CHECKPOINT = 'best_asr_model_wer.pth'

    tokenizer = load_tokenizer()
    model = TransformerASRCTC(vocab_size=tokenizer.get_vocab_size()).to(device)
    checkpoint = torch.load(CHECKPOINT)
    model.load_state_dict(checkpoint['model_state_dict'])

    text = asr(model, tokenizer, sample['audio_features'])
    print(text)