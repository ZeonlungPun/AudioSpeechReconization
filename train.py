import time,os,torch
from torch.optim.lr_scheduler import LinearLR
from dataset_ import LRS2Dataset,tokenizer,collate_fn
from model import TransformerASRCTC
from jiwer import wer
from tqdm import tqdm

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def greedy_decoder(probs,  blank_idx, tokenizer):
    """
    Perform greedy decoding on model predictions (CTC output).

    Args:
        probs (torch.Tensor): The model output, shape (N, T, V), where:
                              - N is the batch size,
                              - T is the time dimension (sequence length),
                              - V is the vocabulary size.
        input_lengths (torch.Tensor): The lengths of the input sequences (before padding).
        blank_idx (int): The index representing the blank token in the output vocabulary.
        tokenizer: The tokenizer used to convert indices to tokens.

    Returns:
        List of decoded strings (list of lists of tokens).
    """
    # Initialize an empty list to store the decoded sequences for each batch
    decoded_sequences = []

    # Iterate over each sequence in the batch
    for i in range(probs.size(0)):  # N = batch size
        # Get the probabilities for the current sequence (size T x V)
        sequence_probs = probs[i]  # Shape (T, V)

        # Initialize the decoded tokens for this sequence
        decoded_tokens = []

        # Initialize variables to keep track of previous token to avoid repeating
        prev_token = None

        # Loop through each time step in the sequence
        for t in range(sequence_probs.size(0)):  # T = sequence length
            # Get the token with the highest probability at time step t
            token = torch.argmax(sequence_probs[t]).item()

            # Skip the blank token (blank_idx) and duplicate tokens
            if token != blank_idx and token != prev_token:
                decoded_tokens.append(token)
                prev_token = token

        # Convert the list of token IDs to actual tokens using the tokenizer
        decoded_sequence = tokenizer.decode(decoded_tokens)

        # Add the decoded sequence to the list for this batch
        decoded_sequences.append(decoded_sequence)

    return decoded_sequences


def decode_targets(batch_token_ids, batch_target_lens, tokenizer):
    """
    Decode the target token IDs into the original text.

    Args:
        batch_token_ids (torch.Tensor): The token IDs for the target sequence, shape (N, max_target_len).
        batch_target_lens (torch.Tensor): The actual lengths of each target sequence, shape (N,).
        tokenizer: The tokenizer used to convert token IDs to actual tokens.

    Returns:
        List of lists of tokens (one list per batch item).
    """
    decoded_targets = []

    for i in range(batch_token_ids.size(0)):  # N = batch size
        # Get the target sequence for the current batch item
        target_len = batch_target_lens[i].item()  # Get the actual length of the target
        target_tokens = batch_token_ids[i, :target_len]  # Extract the relevant portion of the sequence

        # Convert the token IDs into actual tokens using the tokenizer
        decoded_sequence = tokenizer.decode(target_tokens.tolist())

        # Add the decoded sequence to the list
        decoded_targets.append(decoded_sequence)

    return decoded_targets

def train():
    # --- 數據集和模型初始化 ---
    train_ds = LRS2Dataset(split='train')
    train_dataloader = torch.utils.data.DataLoader(dataset=train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                                   collate_fn=collate_fn)
    val_ds = LRS2Dataset(split='val')
    val_dataloader = torch.utils.data.DataLoader(dataset=val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                                 collate_fn=collate_fn)

    model = TransformerASRCTC(vocab_size=tokenizer.get_vocab_size()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # ... (Scheduler and Loss setup) ...
    scheduler = LinearLR(
        optimizer,
        start_factor=1,
        end_factor=0.1,
        total_iters=EPOCHS
    )
    blank_idx = tokenizer.encode('[BLANK]')[0]
    loss_fn = torch.nn.CTCLoss(blank=blank_idx, zero_infinity=True)

    best_wer = float('inf')
    start_epoch = 0

    if os.path.exists(CHECKPOINT):
        # ... (Loading Checkpoint) ...
        checkpoint = torch.load(CHECKPOINT, map_location=device)
        model.load_state_dict(checkpoint)

        if 'best_wer' in checkpoint:
            best_wer = checkpoint['best_wer']
            print(f"Loaded previous best WER: {best_wer:.4f}")
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            print(f"Resuming training from epoch {start_epoch}")

    # --- 訓練循環 ---
    for epoch in range(start_epoch, EPOCHS):
        # ... (Training Phase with tqdm) ...
        start_time = time.time()
        model.train()
        total_train_loss = 0.0
        train_batches = 0

        train_bar = tqdm(train_dataloader,
                         desc=f"Epoch {epoch + 1}/{EPOCHS} (Train)",
                         unit="batch")

        for batch_audio_features, batch_audio_pad_mask, batch_token_ids, batch_input_lens, batch_target_lens in train_bar:
            batch_audio_features, batch_audio_pad_mask, batch_token_ids, batch_input_lens, batch_target_lens = batch_audio_features.to(
                device), batch_audio_pad_mask.to(device), batch_token_ids.to(device), batch_input_lens.to(
                device), batch_target_lens.to(device)
            probs = model(batch_audio_features, batch_audio_pad_mask)

            loss = loss_fn(probs.permute(1, 0, 2), batch_token_ids, batch_input_lens, batch_target_lens)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_batches += 1

            avg_loss_so_far = total_train_loss / train_batches
            current_lr = optimizer.param_groups[0]["lr"]
            train_bar.set_postfix(loss=f'{avg_loss_so_far:.4f}', lr=f'{current_lr:.6f}')

        avg_train_loss = total_train_loss / train_batches
        print(
            f'\n[Train Summary] Epoch {epoch + 1}/{EPOCHS} finished in {time.time() - start_time:.2f}s | Avg Loss: {avg_train_loss:.4f} | LR: {current_lr:.6f}')

        torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                    'best_wer': best_wer, 'epoch': epoch}, CHECKPOINT)
        scheduler.step()

        # ----------------------------
        # 驗證階段 (計算 Loss 和 WER)
        # ----------------------------
        model.eval()
        total_val_loss = 0.0
        val_batches = 0
        all_preds = []
        all_targets = []
        epoch=0
        val_start_time = time.time()
        val_bar = tqdm(val_dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS} (Valid)", unit="batch")

        with torch.no_grad():
            for batch_audio_features, batch_audio_pad_mask, batch_token_ids, batch_input_lens, batch_target_lens in val_bar:
                batch_audio_features, batch_audio_pad_mask, batch_token_ids, batch_input_lens, batch_target_lens = \
                    batch_audio_features.to(device), batch_audio_pad_mask.to(device), batch_token_ids.to(
                        device), batch_input_lens.to(device), batch_target_lens.to(device)

                probs = model(batch_audio_features, batch_audio_pad_mask)  # (T, N, V)

                # 1. 計算損失
                loss = loss_fn(probs.permute(1, 0, 2), batch_token_ids, batch_input_lens, batch_target_lens)
                total_val_loss += loss.item()
                val_batches += 1

                # 2. 解碼預測結果
                preds = greedy_decoder(probs,  blank_idx, tokenizer)

                # 3. 解碼真實標籤
                targets = decode_targets(batch_token_ids, batch_target_lens, tokenizer)
                all_preds.extend(preds)
                all_targets.extend(targets)

                # 更新 tqdm 進度條
                avg_val_loss_so_far = total_val_loss / val_batches
                val_bar.set_postfix(v_loss=f'{avg_val_loss_so_far:.4f}', N=f'{len(targets)}')  # 增加 N 顯示



            avg_val_loss = total_val_loss / val_batches
            current_wer = wer(all_targets, all_preds)
            val_time = time.time() - val_start_time

            print(f'\n----------------------------------------------------------------------------------------')
            print(
                f'| [Validation Summary] Epoch: {epoch + 1}/{EPOCHS} in {val_time:.2f}s | Avg Loss: {avg_val_loss:.4f} | WER: {current_wer:.4f} | Best WER: {best_wer:.4f} |')
            print(f'----------------------------------------------------------------------------------------')

            if current_wer < best_wer:
                print(
                    f'🎉 New best WER achieved! ({best_wer:.4f} -> {current_wer:.4f}). Saving model to {CHECKPOINT}...')
                best_wer = current_wer
                torch.save(model.state_dict(), CHECKPOINT)
            else:
                print(f'Model not saved. Current WER ({current_wer:.4f}) is not better than best WER ({best_wer:.4f}).')


def train2():
    train_ds = LRS2Dataset(split='train')
    dataloader = torch.utils.data.DataLoader(dataset=train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                             collate_fn=collate_fn)
    model = TransformerASRCTC(vocab_size=tokenizer.get_vocab_size()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = LinearLR(
        optimizer,
        start_factor=1,
        end_factor=0.1,
        total_iters=EPOCHS
    )
    loss_fn = torch.nn.CTCLoss(blank=tokenizer.encode('[BLANK]')[0], zero_infinity=True)
    if os.path.exists(CHECKPOINT):
        checkpoint = torch.load(CHECKPOINT)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    model.train()

    samples = 0
    total_loss=0
    for epoch in range(EPOCHS):
        for batch_audio_features, batch_audio_pad_mask, batch_token_ids, batch_input_lens, batch_target_lens in dataloader:
            batch_audio_features, batch_audio_pad_mask, batch_token_ids, batch_input_lens, batch_target_lens = batch_audio_features.to(
                device), batch_audio_pad_mask.to(device), batch_token_ids.to(device), batch_input_lens.to(
                device), batch_target_lens.to(device)
            probs = model(batch_audio_features, batch_audio_pad_mask)
            loss = loss_fn(probs.permute(1, 0, 2), batch_token_ids, batch_input_lens, batch_target_lens)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            samples += len(batch_audio_features)
            total_loss+= loss.item()


        print(f'loss: { epoch: {epoch}, loss: {total_loss/samples}}')
        torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},CHECKPOINT)
        scheduler.step()



if __name__ == '__main__':
    LR = 1e-4
    EPOCHS = 100
    BATCH_SIZE = 24
    CHECKPOINT = 'best_asr_model_wer.pth'



    train()