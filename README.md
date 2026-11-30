# Tiny Language Model
A project made to learn more about machine learning, specifically how LLMs work, by training a small text model from scratch in PyTorch.
The dataset used for training is (a small portion of) the [Hugging Face Wikipedia dataset](https://huggingface.co/datasets/wikimedia/wikipedia)

## Showcases
<img width="971" height="179" alt="Model completing a paragraph that was in its training data perfectly" src="https://github.com/user-attachments/assets/b347bc93-ba8c-45ab-b24c-90bcef147ce4" />
<img width="970" height="90" alt="Model failing horribly at trying to complete a sentence not in its training dataset" src="https://github.com/user-attachments/assets/2682f154-ca3b-4dc6-b136-7da6a43be003" />

<i>An example of an early working version of this model, horrendously overfitted ;(</i>

<img width="826" height="240" alt="Model following basic grammar rules, but repeating itself gravely" src="https://github.com/user-attachments/assets/95ab68e4-105f-4b41-acbf-4cc52e088af7" />

<i>A (slightly) more advanced version, with embedding and padding being better implemented</i>

<img width="869" height="88" alt="Model completing a sentence with actual words and relatively correct grammar" src="https://github.com/user-attachments/assets/33de8725-b166-43ce-acd5-7c12f0c6a72f" />

<i>A result I got after training the model for 40 epochs on 10 wikipedia articles</i>

## How it works
The model uses a very simple per-character tokenizer, that gets fed into an embedding layer, so every character becomes a vector of numbers the model can work with.
Text is padded to a fixed length (basically, a context window of 256 characters), and the model reads it and predicts the next character. Feed that prediction back in, and you can generate text one character at a time.

## Current results
The model was able to learn how to spell! None of the sentences it generates make much sense, but I'm still surprised it was able to pick that up from scratch.

## Trying it yourself
Dependencies:
  -  [PyTorch](https://pytorch.org/)
  -  [numpy](https://numpy.org/)
  -  [pandas](https://pandas.pydata.org/)
  -  [datasets](https://huggingface.co/docs/datasets)

Quick install:
```bash
pip install torch numpy pandas datasets
```
<i>If you want GPU support for PyTorch, grab the right install command for your setup from the [PyTorch install page](https://pytorch.org/get-started/locally/) instead.</i>

To run the project:
```bash
python main.py
```

You will be prompted if you want to train the model or load it. After that, congrats! You have your very own dumb and unoptimized tiny language model!

## Future plans
Ideas for improving the model:

- Fix the repetition problem
- Train on a bigger portion of the dataset (sorry in advance, my PC)
- Add a validation split to catch overfitting early
- Try a better architecture, such as attention

## Training dataset
This project uses a small portion of the [Hugging Face Wikipedia dataset](https://huggingface.co/datasets/wikimedia/wikipedia).

## Contributing
Contributions are greatly appreciated! I can't promise the codebase makes much sense, since this is a learning project. But if you want to untangle whatever I wrote, go for it!

## License
This project is licensed under the [MIT License](License).
