import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm
import time
from transformer_blocks import Block

# -----------------
# TinyGPT Model Definition
# -----------------
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, embedding_dim, block_size, n_heads, n_layers):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

def get_batch(data, block_size, batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

def run_experiment(model_type, corpus_file="One_Piece_Corpus.txt"):
    print(f"\n=========================================")
    print(f"Starting Experiment with Tokenizer: {model_type.upper()}")
    print(f"=========================================")
    
    # Train Tokenizer
    model_prefix = f"tokenizer_{model_type}"
    try:
        # For char, we don't need a large vocab_size, sentencepiece will deduce it
        # Actually it's safer to just set hard_vocab_limit=false or use a fixed size
        if model_type == 'char':
            spm.SentencePieceTrainer.Train(
                input=corpus_file,
                model_prefix=model_prefix,
                model_type=model_type,
                character_coverage=0.9995
            )
        else:
            spm.SentencePieceTrainer.Train(
                input=corpus_file,
                model_prefix=model_prefix,
                vocab_size=100,
                model_type=model_type
            )
    except Exception as e:
        print(f"Error training {model_type} tokenizer: {e}")
        return None, None

    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    
    with open(corpus_file, "r", encoding="utf-8") as f:
        text = f.read()
        
    ids = sp.encode(text, out_type=int)
    data = torch.tensor(ids, dtype=torch.long)
    vocab_size = sp.get_piece_size()
    print(f"[{model_type.upper()}] Vocab Size: {vocab_size}")
    
    # Model Hyperparameters (Kept relatively small for quick experiment)
    block_size = 32
    embedding_dim = 64
    n_heads = 4
    n_layers = 4
    lr = 1e-3
    epochs = 1500
    
    model = TinyGPT(vocab_size, embedding_dim, block_size, n_heads, n_layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    print(f"[{model_type.upper()}] Training Model for {epochs} epochs...")
    start_time = time.time()
    
    final_loss = 0
    for step in range(epochs):
        xb, yb = get_batch(data, block_size)
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        
    print(f"[{model_type.upper()}] Training Complete in {time.time() - start_time:.2f}s. Final Loss: {final_loss:.4f}")
    
    # Generate Text
    context = torch.tensor([sp.encode("Luffy ")], dtype=torch.long)
    out = model.generate(context, max_new_tokens=100)
    generated_text = sp.decode(out[0].tolist())
    
    print(f"[{model_type.upper()}] Generated Text:\n{generated_text}")
    return final_loss, generated_text

if __name__ == "__main__":
    results = {}
    for mt in ['bpe', 'unigram', 'char']:
        loss, text = run_experiment(mt)
        if loss is not None:
            results[mt] = {'loss': loss, 'text': text}
            
    print("\n\n=== FINAL SUMMARY ===")
    for mt, res in results.items():
        print(f"Tokenizer: {mt.upper()} | Final Loss: {res['loss']:.4f}")
