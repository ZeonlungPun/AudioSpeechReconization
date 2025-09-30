import torch,math

AUDIO_FEATURE_SIZE=80
D_MODEL=256
NHEAD=4
DIM_FEED_FORWARD=2048
ENCODER_NUM_LAYERS=12
MAX_SEQ_LEN=2000

class PositionalEmbedding(torch.nn.Module):
    def __init__(self,dim,seq_max_len):
        super().__init__()
        position_idx=torch.arange(0,seq_max_len,dtype=torch.float).unsqueeze(-1)
        position_emb_fill=position_idx*torch.exp(-torch.arange(0,dim,2)*math.log(10000.0)/dim)
        pos_encoding=torch.zeros(seq_max_len,dim)
        pos_encoding[:,0::2]=torch.sin(position_emb_fill)
        pos_encoding[:,1::2]=torch.cos(position_emb_fill)
        self.register_buffer('pos_encoding',pos_encoding)

    def forward(self,x):    # x: (batch_size,seq_len)
        x=x+self.pos_encoding.unsqueeze(0)[:,:x.size()[1],:] # x: (batch_size,seq_len,dim)
        return x


class TransformerASRCTC(torch.nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.audio_fc=torch.nn.Sequential(
            torch.nn.Linear(in_features=AUDIO_FEATURE_SIZE,out_features=D_MODEL),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features=D_MODEL,out_features=D_MODEL)
        )
        self.pos_emb=PositionalEmbedding(dim=D_MODEL,seq_max_len=MAX_SEQ_LEN)
        self.encoder=torch.nn.TransformerEncoder(
            encoder_layer=torch.nn.TransformerEncoderLayer(d_model=D_MODEL,nhead=NHEAD,dim_feedforward=DIM_FEED_FORWARD,batch_first=True,norm_first=True),
            num_layers=ENCODER_NUM_LAYERS
        )
        self.token_emb=torch.nn.Embedding(num_embeddings=vocab_size,embedding_dim=D_MODEL)
        self.prob_fc=torch.nn.Linear(D_MODEL,vocab_size)

    def forward(self,audio_features,audio_pad_mask):
        audio_features=self.audio_fc(audio_features)
        audio_features=self.pos_emb(audio_features)
        enc_out=self.encoder(audio_features,src_key_padding_mask=audio_pad_mask)
        final_out=self.prob_fc(enc_out)
        return torch.nn.functional.log_softmax(final_out,dim=-1)

