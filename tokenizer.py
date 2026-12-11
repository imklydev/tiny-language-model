import model_variables

import tiktoken

tokenizer = tiktoken.get_encoding("o200k_base")

PAD_ID = tokenizer.n_vocab
model_variables.VOCABULARY_SIZE = tokenizer.n_vocab + 1


def tokenize(str):
    return tokenizer.encode(str)

def detokenize(tokenized_str):
    return tokenizer.decode(tokenized_str)

def tokenize_batch(batch):
    return tokenizer.encode_batch(batch)

def detokenize_batch(tokenized_batch):
    return tokenizer.decode_batch(tokenized_batch)

def flatten_batch(batch):
    return [token for element in batch for token in element ]