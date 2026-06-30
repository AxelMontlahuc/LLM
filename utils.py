import torch
from torch.utils.data import IterableDataset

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
    
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())