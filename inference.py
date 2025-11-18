"""
Inference Script for Legal Jargon to Plain English Translation
"""

import torch
import argparse
import os
from models.encoder_decoder import LegalToPlainEnglish
from utils.data_processing import Vocabulary, preprocess_text


def translate_text(model, src_vocab, tgt_vocab, text, device, max_len=100):
    """
    Translate a single legal text to plain English
    
    Args:
        model: Trained translation model
        src_vocab: Source vocabulary
        tgt_vocab: Target vocabulary
        text: Input legal text
        device: Device to run inference on
        max_len: Maximum output length
    Returns:
        translated_text: Translated plain English text
        attention_weights: Attention weights for visualization
    """
    model.eval()
    
    # Preprocess input
    text = preprocess_text(text)
    
    # Convert to indices
    indices = src_vocab.sentence_to_indices(text)
    if len(indices) == 0:
        return "Error: Empty input after preprocessing", None
    
    # Pad to minimum length
    if len(indices) < 3:
        indices.extend([src_vocab.word2idx[src_vocab.PAD_TOKEN]] * (3 - len(indices)))
    
    # Convert to tensor
    src_tensor = torch.tensor([indices], dtype=torch.long).to(device)
    src_lengths = torch.tensor([len(indices)], dtype=torch.long).to(device)
    
    # Translate
    with torch.no_grad():
        translated_indices, attention_weights = model.translate(
            src_tensor, 
            src_lengths, 
            max_len=max_len,
            sos_token=tgt_vocab.word2idx[tgt_vocab.SOS_TOKEN],
            eos_token=tgt_vocab.word2idx[tgt_vocab.EOS_TOKEN]
        )
    
    # Convert to text
    translated_text = tgt_vocab.indices_to_sentence(translated_indices[0].cpu().tolist())
    
    return translated_text, attention_weights


def main():
    parser = argparse.ArgumentParser(description='Translate Legal Jargon to Plain English')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--vocab_dir', type=str, required=True, help='Directory containing vocabulary files')
    parser.add_argument('--text', type=str, help='Legal text to translate')
    parser.add_argument('--input_file', type=str, help='File containing legal texts to translate (one per line)')
    parser.add_argument('--output_file', type=str, help='Output file for translations')
    parser.add_argument('--max_len', type=int, default=100, help='Maximum output length')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f'Using device: {device}')
    
    # Load vocabularies
    print('Loading vocabularies...')
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    
    src_vocab.load(os.path.join(args.vocab_dir, 'src_vocab.pkl'))
    tgt_vocab.load(os.path.join(args.vocab_dir, 'tgt_vocab.pkl'))
    
    print(f'Source vocabulary size: {len(src_vocab)}')
    print(f'Target vocabulary size: {len(tgt_vocab)}')
    
    # Load model
    print('Loading model...')
    checkpoint = torch.load(args.model_path, map_location=device)
    model_config = checkpoint.get('model_config', {
        'embedding_dim': 256,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3
    })
    
    model = LegalToPlainEnglish(
        src_vocab_size=checkpoint['src_vocab_size'],
        tgt_vocab_size=checkpoint['tgt_vocab_size'],
        embedding_dim=model_config['embedding_dim'],
        encoder_hidden_dim=model_config['hidden_dim'],
        decoder_hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print('Model loaded successfully!')
    
    # Translate
    if args.text:
        # Single text translation
        print(f'\nInput (Legal): {args.text}')
        translated, attention = translate_text(model, src_vocab, tgt_vocab, args.text, device, args.max_len)
        print(f'Output (Plain English): {translated}')
        
    elif args.input_file:
        # Batch translation from file
        print(f'\nTranslating texts from {args.input_file}...')
        translations = []
        
        with open(args.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                translated, _ = translate_text(model, src_vocab, tgt_vocab, line, device, args.max_len)
                translations.append({
                    'legal': line,
                    'plain': translated
                })
                print(f'\nLegal: {line}')
                print(f'Plain: {translated}')
        
        # Save to output file if specified
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                for item in translations:
                    f.write(f"{item['legal']}\t{item['plain']}\n")
            print(f'\nTranslations saved to {args.output_file}')
    
    else:
        # Interactive mode
        print('\nInteractive translation mode. Enter legal text to translate (or "quit" to exit):')
        while True:
            text = input('\nLegal text: ')
            if text.lower() in ['quit', 'exit', 'q']:
                break
            
            if text.strip():
                translated, _ = translate_text(model, src_vocab, tgt_vocab, text, device, args.max_len)
                print(f'Plain English: {translated}')


if __name__ == '__main__':
    main()

