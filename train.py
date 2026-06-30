import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

from model import *
from utils import *

dataset = load_dataset(
    "HuggingFaceTB/smollm-corpus", 
    "cosmopedia-v2", 
    split="train",
    streaming=True
)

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

        if step % 1000 == 0:
            print(f"Step {step}, Loss: {loss.item()}")

        if step % 5000 == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": CONFIG
            }, f"checkpoint_step_{step}.pt")

        if step >= 100_000:
            break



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

if __name__ == "__main__":
    train(model, train_loader, optimizer, device)