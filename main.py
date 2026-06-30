import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

CONFIG = {
    "vocab_size": 50257, 
    "context_size": 256, 
    "emb_dim": 300, 
    "n_heads": 6,
    "n_layers": 6, 
    "drop_rate": 0.1,
    "qkv_bias": False
}

dataset = load_dataset(
    "HuggingFaceTB/smollm-corpus", 
    "cosmopedia-v2", 
    split="train",
    streaming=True
)

class Dataset(IterableDataset):
    def __init__(self, dataset, tokenizer, context_size):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.context_size = context_size

    def __iter__(self):
        buffer = []

        for sample in self.dataset:
            text = sample["text"]
            tokens = self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
            buffer.extend(tokens)

            while len(buffer) >= self.context_size+1:
                chunk = buffer[:self.context_size+1]
                buffer = buffer[self.context_size+1:]

                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)

                yield x, y

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_size, dropout, num_heads, qkv_bias):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.Wq = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.Wk = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.Wv = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer("mask", torch.triu(torch.ones(context_size, context_size), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        queries = self.Wq(x) # shape: (b, num_tokens, d_out)
        keys = self.Wk(x)
        values = self.Wv(x)

        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attention_scores = queries @ keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attention_scores.masked_fill_(mask_bool, -torch.inf)

        attention_weights = torch.softmax(attention_scores / keys.shape[-1]**0.5, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context_vec = (attention_weights @ values).transpose(1, 2)

        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec
    
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, correction=0)
        
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
    
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(2.0 / torch.pi) * (x + 0.044715 * torch.pow(x, 3))))
    
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config["emb_dim"], 4 * config["emb_dim"]), 
            GELU(),
            nn.Linear(4 * config["emb_dim"], config["emb_dim"])
        )

    def forward(self, x):
        return self.layers(x)
    
class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadAttention(d_in=config["emb_dim"], d_out=config["emb_dim"], context_size=config["context_size"], num_heads=config["n_heads"], dropout=config["drop_rate"], qkv_bias=config["qkv_bias"])
        self.ff = FeedForward(config)
        self.norm1 = LayerNorm(config["emb_dim"])
        self.norm2 = LayerNorm(config["emb_dim"])
        self.drop = nn.Dropout(config["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.drop(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop(x)
        x = x + shortcut

        return x
    
class LLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(config["vocab_size"], config["emb_dim"])
        self.pos_emb = nn.Embedding(config["context_size"], config["emb_dim"])
        self.drop_emb = nn.Dropout(config["drop_rate"])

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config["n_layers"])]
        )

        self.final_norm = LayerNorm(config["emb_dim"])
        self.out_head = nn.Linear(config["emb_dim"], config["vocab_size"], bias=False)

    def forward(self, x):
        batch_size, seq_len = x.shape
        tok_embeds = self.tok_emb(x)
        positions = torch.arange(seq_len, device=x.device)
        pos_embeds = self.pos_emb(positions)
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)

        x = self.transformer_blocks(x)

        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits
    
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

def train(model, train_loader, optimizer, device):
    model.train()

    for step, (x, y) in enumerate(train_loader):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"Step {step}, Loss: {loss.item()}")

        if step % 1000 == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": CONFIG
            }, f"checkpoint_step_{step}.pt")

        if step >= 100_000:
            break

@torch.no_grad()
def generate(model, tokenizer, prompt, max_output_size, context_size, device):
    model.eval()

    input_ids = text_to_token_ids(prompt, tokenizer).to(device)

    for _ in range(max_output_size):
        current_input = input_ids[:, -context_size:]

        logits = model(current_input)
        logits = logits[:, -1, :]

        next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token_id], dim=-1)

    model.train()

    return token_ids_to_text(input_ids, tokenizer)

tokenizer = tiktoken.get_encoding("gpt2")
train_dataset = Dataset(dataset, tokenizer, CONFIG["context_size"])
train_loader = DataLoader(train_dataset, batch_size=16, num_workers=0)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LLM(CONFIG).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), 
    lr=3e-4, 
    betas=(0.9, 0.95), 
    weight_decay=0.1
)