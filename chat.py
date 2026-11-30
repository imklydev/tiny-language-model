from model import model
import torch

def continue_sentence(sentence, tokens_to_predict, include_input_sentence=True):

    device = "cuda" if sentence.is_cuda else "cpu"

    inputs = sentence

    predictions = []

    while(tokens_to_predict):

        prediction = torch.argmax(model(inputs)).to(device)

        inputs = inputs.tolist()

        inputs = inputs[1:]
        inputs.append(prediction)


        predictions.append(prediction)

        inputs = torch.tensor(inputs, dtype=torch.float32).to(device)

        tokens_to_predict -= 1

    if(include_input_sentence):
        return torch.tensor(sentence.tolist() + predictions)
    else:
        return torch.tensor(predictions)