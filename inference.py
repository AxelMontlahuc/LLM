import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

from model import *
from utils import *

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

    return token_ids_to_text(input_ids, tokenizer)



tokenizer = tiktoken.get_encoding("gpt2")

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load("checkpoint-36M.pt", map_location=device)
model = LLM(checkpoint["config"]).to(device)
model.load_state_dict(checkpoint["model"])


if __name__ == "__main__":
    prompt = input("Enter a prompt: ")
    output = generate(model, tokenizer, prompt, max_output_size=100, context_size=checkpoint["config"]["context_size"], device=device)
    print(f"Generated output: {output}")