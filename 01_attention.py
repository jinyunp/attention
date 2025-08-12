# IMPORT LIBRARIES
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, RandomSampler
from transformers import MarianTokenizer


# 학습용 데이터셋 구조체
class CustomDataset(torch.utils.data.Dataset): 
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return self.data.shape[0]
    
    def __getitem__(self, idx):
        src = self.data.iloc[idx, 0]
        trg = self.data.iloc[idx, 1]
        return (src, trg)

# 추론용 데이터셋 구조체
class TranslationDataset(torch.utils.data.Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]
    

# Scaled Dot-Product Attention
class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, query, key, value, mask=None):
        # query, key, value는 [batch_size, num_heads, seq_len, head_dim] 형태여야 함
        attn_output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return attn_output

# Encoder class using GRU
class Encoder(nn.Module):    ############
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, drop_p):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, hidden_size, num_layers, dropout=drop_p, batch_first=True)
        self.dropout = nn.Dropout(drop_p)
        
    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden
    
# Decoder class using GRU
class Decoder(nn.Module):   ############
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, drop_p, n_heads):
        super(Decoder, self).__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.attention = ScaledDotProductAttention()
        self.rnn = nn.GRU(embed_size + hidden_size, hidden_size, num_layers, dropout=drop_p, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(drop_p)
        self.n_heads = n_heads
        self.hidden_size = hidden_size

        
    def forward(self, x, hidden, encoder_outputs):
        x = x.unsqueeze(1)
        embedded = self.dropout(self.embedding(x))  # [batch_size, 1, emb_dim]

         # Prepare for attention
        query = hidden[-1].unsqueeze(1)  # [batch_size, 1, hidden_dim]
        key = encoder_outputs  # [batch_size, src_len, hidden_dim]
        value = encoder_outputs  # [batch_size, src_len, hidden_dim]

        # Apply scaled dot-product attention
        attention_output = self.attention(query, key, value)  # [batch_size, 1, hidden_dim]
        
        # Concatenate the attention output with the embedded input for the GRU input
        rnn_input = torch.cat((embedded, attention_output), dim=2)  # [batch_size, 1, emb_dim + hidden_dim]

        output, hidden = self.rnn(rnn_input, hidden)  # [batch_size, seq_len, hidden_dim]
        
        prediction = self.fc_out(output.squeeze(1))  # [batch_size, seq_len, vocab_size]

        # predictions = self.fc(outputs.squeeze(1))
        return prediction, hidden
    
# Seq2Seq class combining Encoder and Decoder    
class Seq2Seq(nn.Module):   ############

    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
    def forward(self, params, src, trg=None, trg_vocab_size=None, teacher_forcing_ratio=0.5, inference=False):
        max_len = params['max_len']
        batch_size = src.shape[0]
        if trg is not None:
            trg_len = trg.shape[1]
        outputs = torch.zeros(batch_size, max_len if inference else trg_len, trg_vocab_size).to(self.device)
        
        # Encode the source sequence
        enc_outputs, enc_hidden = self.encoder(src)
        
        # If we are in inference mode, we don't use the actual target sequence
        if inference:
            # We assume that <SOS> (start-of-sequence) token is the first token (index 0)
            x = torch.zeros(batch_size).long().to(self.device)  # SOS token
            for t in range(1, max_len):
                dec_outputs, dec_hidden = self.decoder(x, enc_hidden, enc_outputs)
                outputs[:, t] = dec_outputs
                top1 = dec_outputs.argmax(1)  # Get the token with the highest probability
                x = top1  # Set the next input as the predicted token
                # You could also add an end-of-sequence (EOS) check here to stop early
        else:
            # Use the target sequence during training
            x = trg[:, 0]  # First input to the decoder is the <SOS> token (start token)
            for t in range(1, trg_len):
                dec_outputs, dec_hidden = self.decoder(x, enc_hidden, enc_outputs)
                outputs[:, t] = dec_outputs
                top1 = dec_outputs.argmax(1)
                # Decide whether to use teacher forcing
                x = trg[:, t] if np.random.random() < teacher_forcing_ratio else top1
        
        return outputs

# EarlyStop 구현 클래스
class EarlyStopping:
        def __init__(self, patience=10, verbose=False, delta=0, target_loss=None):
            self.patience = patience
            self.verbose = verbose
            self.counter = 0
            self.best_score = None
            self.early_stop = False
            self.val_loss_min = np.Inf
            self.delta = delta
            self.target_loss = target_loss

        def __call__(self, val_loss, model):
            score = -val_loss

            if self.target_loss is not None and val_loss <= self.target_loss:
                self.early_stop = True
                if self.verbose:
                    print(f'Target loss {self.target_loss} reached. Stopping training.',flush=True)
                return

            if self.best_score is None:
                self.best_score = score
            elif score < self.best_score + self.delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
                    if self.verbose :
                        print(f'No improvement for {self.patience} epochs. Early stopping.',flush=True)
            else:
                self.best_score = score
                self.counter = 0

def loss_epoch(model, dataloader, criterion, optimizer, params, epoch):
    epoch_loss = 0
    tokenizer=params['tokenizer']
    max_len = params['max_len']

    for batch_idx, (src, trg) in enumerate(dataloader):
        print(f'{batch_idx+1}/{len(dataloader)} batch processing within #{epoch+1} epoch', end='\r')
        # Move both src and trg to the device
        src = tokenizer(src, padding=True, truncation=True, max_length=max_len, return_tensors='pt').input_ids
        trg = tokenizer(trg, padding=True, truncation=True, max_length=max_len, return_tensors='pt').input_ids
        
        optimizer.zero_grad()
        output = model(params, src, trg, trg_vocab_size=params['tokenizer'].vocab_size)   #############################
        # output = model(src, trg, trg_vocab_size=params['tokenizer'].vocab_size)
        
        # Reshape output and target for loss computation
        output = output[:, 1:].reshape(-1, output.shape[-1])
        trg = trg[:, 1:].reshape(-1)
        loss = criterion(output, trg)

        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
    return epoch_loss / len(dataloader)

def Train(model, dataloader, criterion, optimizer, params):
    model.train()
    history = []
    for epoch in range(params['epoch']):
        epoch_loss = loss_epoch(model, dataloader, criterion, optimizer, params, epoch)
        history.append(epoch_loss)
        
    return history

def Test(model, dataloader, params):  #############################
    tokenizer = params['tokenizer']
    max_len = params['max_len']
    vocab_size = tokenizer.vocab_size

    # model.eval()
    translated_sentences = []
    with torch.no_grad():
        for src_batch in tqdm(dataloader):
            src_batch = tokenizer(src_batch, padding=True, truncation=True, max_length=max_len, return_tensors='pt').input_ids
           
            output = model(params, src_batch, trg_vocab_size=vocab_size, teacher_forcing_ratio=0, inference=True)
            
            # Get the predicted token IDs
            _, predicted_ids = torch.max(output, dim=-1)
            
            # Convert to list and check for repetitive patterns
            for sentence_ids in predicted_ids:
                sentence_list = sentence_ids.tolist()
                
                # # 찾은 EOS 토큰 이후의 모든 토큰을 무시합니다.
                # if tokenizer.eos_token_id in sentence_list:
                #     sentence_list = sentence_list[:sentence_list.index(tokenizer.eos_token_id)]
                
                # 다시 텍스트로 변환
                translated_text = tokenizer.decode(sentence_list, skip_special_tokens=True)
                translated_sentences.append(translated_text)

    return translated_sentences



def main():
    # ==================================================
    # Step 1: 데이터 준비
    # Pandas DataFrame 형식으로 학습 데이터를 준비합니다.
    # 학습 데이터는 ecmData 변수에 저장되어야 합니다. 
    # 입력 데이터 예시
    ecmData = pd.read_csv('kor2.txt', sep='\t', encoding='cp949', header=None) 
    # ==================================================
    # Step 2: 데이터 전처리
    custom_DS = CustomDataset(ecmData)
    train_DL = torch.utils.data.DataLoader(custom_DS, batch_size=BATCH_SIZE, shuffle=True)

    test_dataset = TranslationDataset(ecmData.iloc[:,0]) 
    test_DL = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=lambda x: x)
    # ==================================================
    # Step 3: 모델 및 학습 설정
    BATCH_SIZE = 16
    EPOCH = 50
    max_len = 256
    drop_p = 0.1

    d_model = 128
    n_layers = 2

    d_hidden = 512 
    n_heads = 8 ##########

    tokenizer = MarianTokenizer.from_pretrained(r"C:\Program Files\ECMiner\ECMiner_x64_withVOD_v.5.2.0.7592_20240719\Miniconda3\ModelSrc\Transformer_Transformer\model_directory")
    vocab_size = tokenizer.vocab_size
    pad_idx = tokenizer.pad_token_id

    params = {
        'batch_size': BATCH_SIZE,
        'epoch': EPOCH,
        'max_len': max_len,
        'tokenizer': tokenizer,
        'device': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        'early_stopping' : EarlyStopping(verbose=True, target_loss = 0.0001)
    }

    # 학습 모델 구성
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    encoder = Encoder(vocab_size, d_model, d_hidden, n_layers, drop_p)
    decoder = Decoder(vocab_size, d_model, d_hidden, n_layers, drop_p, n_heads) ##########
    model = Seq2Seq(encoder, decoder, params['device']).to(params['device'])
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    # ==================================================
    # Step 4: 모델 학습
    train_losses = Train(model, train_DL, criterion, optimizer, params)

    # ==================================================
    # Step 5: 학습 결과 생성
    model.eval()
    all_translations = Test(model, test_DL, params) 

    ecmData['YHAT'] = all_translations
    ecmData = ecmData['YHAT'].replace('', '!!!Translation failed due to insufficient model training!!!')
    # ==================================================
    # Step 6: 결과 및 모델 저장
    torch.save(model, "모델 저장 경로 입력")
    ecmData.to_csv("결과 저장 경로 입력", index = False, encoding = 'CP949')


if __name__ == "__main__":
    main()