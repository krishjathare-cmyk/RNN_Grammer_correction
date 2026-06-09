# Grammar Correction Using RNN

## What We Have Done

In this project, we built a grammar correction model using a sequence-to-sequence Recurrent Neural Network in PyTorch. The goal of the project is simple: give the model an incorrect English sentence and train it to generate the corrected version.

The dataset is stored in `Grammar Correction.csv`. It contains sentence pairs such as:

| Ungrammatical Statement | Standard English |
| --- | --- |
| `I goes to the store everyday.` | `I go to the store everyday.` |
| `They was playing soccer last night.` | `They were playing soccer last night.` |
| `She have completed her homework.` | `She has completed her homework.` |

In `RNN.ipynb`, we implemented the complete training pipeline:

1. Loaded the CSV file using `pandas`.
2. Selected the two important columns: `Ungrammatical Statement` and `Standard English`.
3. Cleaned every sentence by lowercasing it and removing unnecessary characters.
4. Tokenized sentences by splitting them into words.
5. Added special tokens:
   - `<pad>` for padding short sentences.
   - `<unk>` for unknown words.
   - `<sos>` for the start of the decoder sentence.
   - `<eos>` for the end of the decoder sentence.
6. Built a shared vocabulary from both incorrect and corrected sentences.
7. Converted words into integer IDs using `word2idx`.
8. Padded all sentences to fixed lengths so they can be processed in batches.
9. Created a custom `GrammarDataset` and `DataLoader`.
10. Built an encoder-decoder RNN model.
11. Trained the model using cross-entropy loss.
12. Added a prediction function that generates corrected sentences one word at a time.

So the project is not only about training a model. It also demonstrates the full NLP pipeline: text preprocessing, vocabulary creation, sequence preparation, model design, training, and inference.

## Why We Needed An RNN

Grammar correction is a sequence problem. A sentence is not just a bag of independent words. The meaning and grammar of each word depends on the words before and after it.

For example:

```text
They was playing soccer last night.
```

The word `was` is wrong because the subject is `They`. To correct it to `were`, the model must understand the relationship between words in order:

```text
They were playing soccer last night.
```

A normal feed-forward neural network is not a natural fit for this task because it does not remember previous words while reading a sentence. It receives a fixed-size input and produces an output, but language is variable-length and order-sensitive.

An RNN is useful here because it reads a sequence step by step. At each word, it updates a hidden state. This hidden state acts like a memory of what the model has read so far. That makes RNNs suitable for tasks like:

- text generation
- translation
- sentiment analysis
- grammar correction
- speech recognition
- sequence labeling

Our project uses an RNN because grammar correction requires converting one sequence into another sequence:

```text
wrong sentence -> corrected sentence
```

This is why we used a sequence-to-sequence architecture with an encoder and a decoder.

## What Is An RNN?

A Recurrent Neural Network is a neural network designed for sequential data. Unlike a normal neural network, an RNN reuses the same layer again and again across time steps.

If the input sentence is:

```text
i goes to the store everyday.
```

the RNN processes it like this:

```text
i -> goes -> to -> the -> store -> everyday.
```

At every step, the RNN takes two things:

1. the current word embedding
2. the hidden state from the previous word

Then it produces:

1. an output for the current time step
2. a new hidden state

Conceptually:

```text
new_hidden = RNN(current_word, previous_hidden)
```

The hidden state is the important part. It carries information from earlier words. In our project, the encoder uses the final hidden state as a compressed representation of the whole ungrammatical input sentence.

## Code Structure Of This Project

The main implementation is inside `RNN.ipynb`. The notebook is organized into these major parts.

### 1. Imports

We import:

- `re` for text cleaning
- `Counter` for vocabulary-related work
- `Path` for handling the CSV path
- `pandas` for reading the dataset
- `torch` and `torch.nn` for building the model
- `Dataset` and `DataLoader` for batching

The notebook also selects the device:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

This means the model uses GPU if available, otherwise CPU.

### 2. Dataset Loading

The dataset is loaded from:

```python
Grammar Correction.csv
```

Only two columns are used:

```python
db = db[["Ungrammatical Statement", "Standard English"]].dropna()
```

The input sentence comes from `Ungrammatical Statement`, and the target sentence comes from `Standard English`.

### 3. Text Cleaning And Tokenization

The function `clean_text` lowercases the sentence and keeps only useful characters:

```python
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9?.!,']+", " ", text)
    return text.strip()
```

Then `tokenize` splits each sentence by spaces:

```python
def tokenize(text):
    return text.split()
```

Example:

```text
I goes to the store everyday.
```

becomes:

```text
['i', 'goes', 'to', 'the', 'store', 'everyday.']
```

### 4. Special Tokens

The target sentence is wrapped with start and end markers:

```python
target_text = target_text.apply(lambda tokens: [SOS] + tokens + [EOS])
```

So:

```text
i go to the store everyday.
```

becomes:

```text
<sos> i go to the store everyday. <eos>
```

This is needed because the decoder must know where to start and when to stop.

### 5. Vocabulary

The vocabulary is built from both source and target tokens. In the notebook, the vocabulary size is:

```text
4916
```

The special token IDs are:

```text
PAD = 0
UNK = 1
SOS = 2
EOS = 3
```

Two dictionaries are created:

```python
word2idx = {word: idx for idx, word in enumerate(vocab)}
idx2word = {idx: word for word, idx in word2idx.items()}
```

`word2idx` converts words into numbers for the model.
`idx2word` converts predicted numbers back into readable words.

### 6. Padding

Neural networks process batches efficiently, but sentences have different lengths. So all input sentences are padded to `max_input_len`, and all target sentences are padded to `max_target_len`.

The padding function is:

```python
def pad_sequence(ids, max_len):
    ids = ids[:max_len]
    return ids + [pad_idx] * (max_len - len(ids))
```

This makes every sentence in a batch the same length.

### 7. Dataset And DataLoader

The custom dataset class is:

```python
class GrammarDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]
```

Each item returns:

```text
(source_sentence_ids, target_sentence_ids)
```

The DataLoader uses:

```python
batch_size = 32
shuffle=True
```

This means the model trains on batches of 32 sentence pairs and the data order changes every epoch.

## RNN Architecture In This Project

The project uses a sequence-to-sequence model:

```text
EncoderRNN -> hidden state -> DecoderRNN -> corrected sentence
```

There are three main model classes:

1. `EncoderRNN`
2. `DecoderRNN`
3. `Seq2Seq`

The hyperparameters are:

```python
embedding_dim = 128
hidden_dim = 256
learning_rate = 0.001
```

The model uses `nn.RNN`, not LSTM or GRU. This is the simplest recurrent architecture.

## Encoder: Reading The Wrong Sentence

The encoder is defined as:

```python
class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

    def forward(self, x):
        embedded = self.embedding(x)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden
```

The encoder receives the wrong sentence as token IDs.

Example:

```text
they was playing soccer last night
```

First, each word ID is passed through the embedding layer. The embedding layer converts each word number into a dense vector of size `128`.

So the input changes from:

```text
[batch_size, input_length]
```

to:

```text
[batch_size, input_length, 128]
```

Then the embedded sequence goes into `nn.RNN`. The RNN reads the sentence word by word and returns:

- `outputs`: hidden representation for every word
- `hidden`: final hidden state after reading the full sentence

In this implementation, the most important value is `hidden`. It is passed to the decoder and acts as the summary of the input sentence.

## Decoder: Generating The Correct Sentence

The decoder is defined as:

```python
class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden):
        embedded = self.embedding(x)
        output, hidden = self.rnn(embedded, hidden)
        predictions = self.fc(output)
        return predictions, hidden
```

The decoder receives:

1. the target input tokens
2. the final hidden state from the encoder

During training, the decoder is given the correct previous words. This is called teacher forcing.

For example, if the corrected target is:

```text
<sos> they were playing soccer last night <eos>
```

then the decoder input is:

```text
<sos> they were playing soccer last night
```

and the expected output is:

```text
they were playing soccer last night <eos>
```

That is why the notebook uses:

```python
decoder_input = target[:, :-1]
target_output = target[:, 1:]
```

The decoder predicts a probability score for every word in the vocabulary at every time step. The final linear layer:

```python
self.fc = nn.Linear(hidden_dim, vocab_size)
```

converts the RNN hidden output into vocabulary-sized predictions.

If the vocabulary size is `4916`, then at every time step the decoder produces `4916` scores. The word with the highest score is treated as the predicted word during inference.

## Seq2Seq Wrapper

The full model connects encoder and decoder:

```python
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, source, target):
        encoder_outputs, hidden = self.encoder(source)
        decoder_input = target[:, :-1]
        predictions, hidden = self.decoder(decoder_input, hidden)
        return predictions
```

The flow is:

```text
source sentence
    -> encoder embedding
    -> encoder RNN
    -> final hidden state
    -> decoder RNN
    -> linear layer
    -> predicted corrected sentence tokens
```

In this implementation, `encoder_outputs` is returned but not used by the decoder. Only the final `hidden` state is used. This is important because it means the decoder must rely on one compressed vector to understand the full input sentence.

## Training Process

The model is trained for:

```python
EPOCHS = 200
```

The loss function is:

```python
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
```

This is correct for word prediction because the model is choosing one word from the vocabulary at every decoder step. `ignore_index=pad_idx` tells the loss function not to punish the model for padded positions.

The optimizer is:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
```

During training:

1. The source sentence is passed into the encoder.
2. The encoder returns a final hidden state.
3. The decoder receives the shifted target sentence.
4. The model predicts the next word at each position.
5. Predictions are reshaped to:

```text
[batch_size * target_length, vocab_size]
```

6. Target outputs are reshaped to:

```text
[batch_size * target_length]
```

7. Cross-entropy loss is calculated.
8. Backpropagation updates the encoder and decoder weights.

The loss starts high and decreases, but it later stops improving strongly. In the notebook, it falls from around `6.6` to around `0.8`, then mostly plateaus. This shows that the model learned some patterns, but it did not become a strong grammar corrector.

## Prediction Process

During prediction, the model does not know the correct target sentence. So it cannot use teacher forcing.

The function `predict_sentence(sentence)` works like this:

1. Clean and tokenize the input sentence.
2. Convert words to IDs.
3. Pad the input to `max_input_len`.
4. Pass the source sentence through the encoder.
5. Start the decoder with `<sos>`.
6. Predict one word.
7. Feed the predicted word back into the decoder.
8. Repeat until `<eos>` is predicted or the maximum target length is reached.

This is called greedy decoding because the model always chooses the highest-probability word at each step.

The inference loop uses:

```python
pred_id = output.argmax(dim=-1)[:, -1].item()
```

This picks the most likely token at the current step.

## Why The Model Does Not Work Well

Even though the model is correctly built as a learning project, it does not work well as a real grammar correction system. The low accuracy is expected because the architecture is too simple for the task.

### 1. A Simple RNN Has Weak Memory

The encoder compresses the whole sentence into one final hidden state. For short sentences, this may work sometimes. For longer or more complex sentences, too much information is squeezed into a single vector.

Grammar correction often needs details from different parts of the sentence. A simple RNN may forget early words by the time it reaches the end.

### 2. Vanishing Gradient Problem

Simple RNNs suffer from vanishing gradients. During backpropagation through many time steps, gradients can become very small. When this happens, the model struggles to learn long-distance relationships.

For grammar correction, long-distance relationships matter:

```text
The list of books on the tables are missing.
```

The correct verb depends on the real subject, not just the closest noun. A simple RNN often struggles with this kind of dependency.

### 3. No Attention Mechanism

In this implementation, the decoder only receives the final hidden state from the encoder. It does not directly look back at the input words while generating the output.

That means when producing a corrected word, the decoder cannot focus on the specific source word that caused the error.

For example, to fix:

```text
They was playing soccer last night.
```

the decoder should focus on `They` and `was` together. But our decoder only has the compressed hidden state, not a direct attention view over the input sentence.

### 4. Exposure Bias

During training, the decoder receives the correct previous word from the target sentence. During prediction, it receives its own previous prediction.

This creates a mismatch:

```text
training:   correct previous word -> next word
inference:  predicted previous word -> next word
```

If the model makes one wrong prediction, that mistake is fed back into the decoder and can cause more mistakes.

### 5. Greedy Decoding Is Limited

The prediction function uses greedy decoding. It always chooses the most likely word at each step. This can miss better full-sentence corrections because the best word at one step may not lead to the best final sentence.

More advanced systems often use beam search or transformer-based decoding strategies.

### 6. Small And Pattern-Limited Dataset

The dataset contains useful examples, but grammar correction is a very large language problem. A model must learn many types of errors:

- subject-verb agreement
- tense errors
- article errors
- preposition errors
- word order
- missing words
- extra words
- punctuation
- spelling variation

A small RNN trained from scratch does not have enough language knowledge to generalize well to unseen sentences.

### 7. Word-Level Tokenization

The model uses simple `split()` tokenization. This causes problems because punctuation stays attached to words:

```text
everyday.
```

is treated differently from:

```text
everyday
```

Also, unknown words become `<unk>`, so the model loses information when it sees words outside the vocabulary.

Modern NLP systems usually use subword tokenization, such as Byte Pair Encoding or WordPiece, so they can handle rare and unseen words better.

## Shortcomings Of RNNs

The main shortcomings of RNNs are:

1. They process tokens sequentially, so training is slow compared with parallel architectures.
2. They struggle with long-range dependencies.
3. They often forget earlier context.
4. Simple RNNs suffer from vanishing gradients.
5. They compress too much information into a fixed-size hidden state.
6. Without attention, the decoder cannot directly focus on important input words.
7. They are sensitive to prediction mistakes during inference.
8. They do not scale well to very large datasets and long sequences.

LSTMs and GRUs were introduced to improve some of these problems. They use gates to control what information is remembered or forgotten. However, even LSTMs and GRUs still process sequences step by step, which limits parallel training.

## How This Led To Transformers

Transformers were introduced because RNN-based models had serious limitations for large language tasks.

The key idea in transformers is attention. Instead of forcing the model to remember everything in one hidden state, attention allows every token to directly look at other relevant tokens.

For grammar correction, this is powerful because the model can connect related words even if they are far apart.

Example:

```text
The students in the classroom was noisy.
```

A transformer can directly compare `students` and `was`, then decide that the verb should be `were`.

Transformers improved over RNNs because:

- they use self-attention to model relationships between all words
- they do not need to process words strictly one by one during training
- they handle long-range dependencies better
- they scale better with large datasets
- they support pretraining on massive text corpora
- they work well with subword tokenization

This is why modern grammar correction tools and large language models are usually transformer-based, not simple RNN-based.

## Conclusion

This project is a good learning implementation of grammar correction using an encoder-decoder RNN. It shows how a sentence can be converted into another sentence using sequence-to-sequence learning.

The model teaches the core ideas clearly:

- how to prepare text data
- how to build a vocabulary
- how to use special tokens
- how an encoder reads an input sequence
- how a decoder generates an output sequence
- how teacher forcing works
- why inference is harder than training

However, the model has low accuracy because grammar correction is too complex for a simple RNN trained from scratch. The architecture has weak memory, no attention mechanism, limited tokenization, and limited generalization. These problems are exactly what pushed NLP research toward attention-based models and finally transformers.
