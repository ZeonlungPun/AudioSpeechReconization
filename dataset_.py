from process_data import load_sample,load_metadata,load_tokenizer
import torch
import torch.utils

class LRS2Dataset:
    def __init__(self, split='train'):
        self.metas = load_metadata(f'./{split}.txt')

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, idx):
        metaname = self.metas[idx]
        sample = load_sample(metaname)

        audio_features = sample['audio_features']
        token_ids = torch.tensor(sample['tokens'], dtype=torch.long)
        return audio_features, token_ids

tokenizer=load_tokenizer()
def collate_fn(batch):
    batch_audio_features=[]
    batch_input_lens=[]
    batch_target_lens=[]
    batch_token_ids=[]
    max_token_lens=0
    max_audio_steps=0
    for sample in batch:
        batch_audio_features.append(sample[0])
        batch_input_lens.append(len(sample[0]))
        batch_token_ids.append(sample[1])
        batch_target_lens.append(len(sample[1]))
        max_audio_steps=max(max_audio_steps,len(sample[0]))
        max_token_lens=max(max_token_lens,len(sample[1]))
    # audio features padding zero
    batch_audio_pad_mask=[]
    for i,audio_features in enumerate(batch_audio_features):
        batch_audio_features[i]=torch.cat([audio_features,torch.zeros(max_audio_steps-len(audio_features),audio_features.shape[1])])
        batch_audio_pad_mask.append(torch.cat([torch.zeros(len(audio_features)),torch.ones(max_audio_steps-len(audio_features))]))
    # token ids padding [PAD]
    pad=tokenizer.encode('[PAD]')[0]
    for i,token_ids in enumerate(batch_token_ids):
        batch_token_ids[i]=torch.cat([token_ids,torch.full((max_token_lens-len(token_ids),),pad)])
    return torch.stack(batch_audio_features,dim=0),\
        torch.stack(batch_audio_pad_mask,dim=0).bool(),\
        torch.stack(batch_token_ids,dim=0),\
        torch.tensor(batch_input_lens,dtype=torch.long),\
        torch.tensor(batch_target_lens,dtype=torch.long)