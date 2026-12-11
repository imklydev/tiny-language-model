from model import model
import torch
import torch.nn.functional as F

@torch.no_grad()
def continue_sentence(
    sentence,
    tokens_to_predict,
    include_input_sentence=True,
    repetition_penalty=1.3,
    penalty_window=64,
    temperature=0.0,      # 0 = greedy (argmax)
    top_k=50,
):
    device = sentence.device
    n = len(sentence)                                  # context window size
    history = [int(t) for t in sentence.tolist()]      # all tokens so far
    generated = []

    for _ in range(tokens_to_predict):
        window = torch.tensor(history[-n:], dtype=torch.long, device=device)
        logits = model(window).view(-1).float()        # (VOCABULARY_SIZE,)

        # repetition penalty on recently seen tokens
        recent = torch.tensor(list(set(history[-penalty_window:])), device=device)
        scores = logits[recent]
        logits[recent] = torch.where(scores > 0,
                                     scores / repetition_penalty,
                                     scores * repetition_penalty)

        # pick the next token
        if temperature == 0:
            next_token = torch.argmax(logits).item()
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, top_k).values[-1]
                logits[logits < kth] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()

        history.append(next_token)
        generated.append(next_token)

    out = history if include_input_sentence else generated
    return torch.tensor(out, dtype=torch.long)