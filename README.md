# Legal Jargon to Plain English Translation

A neural machine translation system that converts legal jargon into plain English using an encoder-decoder architecture with attention mechanism.

## Project Overview

This project implements a sequence-to-sequence neural network model that treats legal-to-plain English conversion as a translation task. The architecture combines:

- **Encoder-Decoder Architecture**: Processes legal text and generates simplified output
- **Attention Mechanism**: Focuses on relevant legal terms while generating plain language equivalents

## Architecture

### Components

1. **Encoder**: Bidirectional LSTM that processes legal text and creates contextual representations
2. **Attention Mechanism**: Bahdanau-style attention that allows the decoder to focus on relevant parts of the legal text
3. **Decoder**: LSTM decoder with attention that generates plain English translations

### Model Details

- **Embedding Dimension**: 256 (configurable)
- **Hidden Dimension**: 256 (configurable)
- **LSTM Layers**: 2 (configurable)
- **Dropout**: 0.3 (configurable)
- **Attention**: Bahdanau (additive) attention mechanism

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Format

The training data should be in a tab-separated format with legal text and plain English pairs:

```
legal_text_1	plain_english_1
legal_text_2	plain_english_2
...
```

Example:
```
pursuant to the provisions herein	according to the rules here
the party of the first part agrees	the first person agrees
```

## Usage

### Training

Train the model on your dataset:

```bash
python train.py --data_path data/train.txt --output_dir checkpoints --epochs 50 --batch_size 32
```

**Training Arguments:**
- `--data_path`: Path to training data file (required)
- `--output_dir`: Directory to save checkpoints (default: `./checkpoints`)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--learning_rate`: Learning rate (default: 0.001)
- `--embedding_dim`: Embedding dimension (default: 256)
- `--hidden_dim`: Hidden dimension (default: 256)
- `--num_layers`: Number of LSTM layers (default: 2)
- `--dropout`: Dropout rate (default: 0.3)
- `--max_len`: Maximum sequence length (default: 128)
- `--min_freq`: Minimum word frequency for vocabulary (default: 2)
- `--clip_grad`: Gradient clipping value (default: 1.0)
- `--save_every`: Save checkpoint every N epochs (default: 5)
- `--device`: Device to use - cuda/cpu/auto (default: auto)

### Inference

#### Single Text Translation

```bash
python inference.py --model_path checkpoints/best_model.pt --vocab_dir checkpoints/vocabularies --text "pursuant to the provisions herein"
```

#### Batch Translation from File

```bash
python inference.py --model_path checkpoints/best_model.pt --vocab_dir checkpoints/vocabularies --input_file input.txt --output_file output.txt
```

#### Interactive Mode

```bash
python inference.py --model_path checkpoints/best_model.pt --vocab_dir checkpoints/vocabularies
```

**Inference Arguments:**
- `--model_path`: Path to trained model checkpoint (required)
- `--vocab_dir`: Directory containing vocabulary files (required)
- `--text`: Single legal text to translate
- `--input_file`: File containing legal texts (one per line)
- `--output_file`: Output file for translations
- `--max_len`: Maximum output length (default: 100)
- `--device`: Device to use - cuda/cpu/auto (default: auto)

## Project Structure

```
Legal Jargons/
├── models/
│   └── encoder_decoder.py      # Encoder-Decoder model with attention
├── utils/
│   └── data_processing.py      # Data preprocessing and vocabulary utilities
├── train.py                    # Training script
├── inference.py                # Inference script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Model Architecture Details

### Encoder
- Bidirectional LSTM that processes the entire legal text
- Creates contextual representations for each word
- Outputs: encoder outputs, hidden states, and cell states

### Attention Mechanism
- Bahdanau (additive) attention
- Computes attention weights over encoder outputs
- Produces context vectors that guide translation

### Decoder
- LSTM decoder that generates plain English word by word
- Uses attention context at each step
- Implements teacher forcing during training

## Training Tips

1. **Data Quality**: Ensure high-quality parallel data with accurate legal-to-plain English pairs
2. **Vocabulary Size**: Adjust `--min_freq` to control vocabulary size and handle rare words
3. **Sequence Length**: Set `--max_len` based on your data's typical sentence lengths
4. **Learning Rate**: Start with default 0.001 and adjust if training is unstable
5. **Batch Size**: Adjust based on available GPU memory
6. **Early Stopping**: Monitor validation loss and stop if it stops improving

## Evaluation

The model saves:
- Best model checkpoint (lowest validation loss)
- Periodic checkpoints every N epochs
- Training history (losses over time)

## Future Enhancements

- Beam search for better translations
- BLEU score evaluation
- Attention visualization
- Pre-trained embeddings (e.g., Word2Vec, GloVe)
- Transformer architecture option
- Multi-GPU training support

## License

This project is provided as-is for educational and research purposes.

## Citation

If you use this code in your research, please cite:

```
Legal Jargon to Plain English Translation using Neural Machine Translation
Encoder-Decoder Architecture with Attention Mechanism
```

