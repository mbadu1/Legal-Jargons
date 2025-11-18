"""
Example usage script for Legal Jargon Translation
This demonstrates how to use the trained model for translation
"""

import torch
from models.encoder_decoder import LegalToPlainEnglish
from utils.data_processing import Vocabulary, preprocess_text
import os

def example_translation():
    """Example of translating legal text to plain English"""
    
    # Check if model exists
    model_path = 'checkpoints/best_model.pt'
    vocab_dir = 'checkpoints/vocabularies'
    
    if not os.path.exists(model_path):
        print("Model not found. Please train the model first using:")
        print("python train.py --data_path data/sample_data.txt --output_dir checkpoints")
        return
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load vocabularies
    print('Loading vocabularies...')
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    src_vocab.load(os.path.join(vocab_dir, 'src_vocab.pkl'))
    tgt_vocab.load(os.path.join(vocab_dir, 'tgt_vocab.pkl'))
    
    # Load model
    print('Loading model...')
    checkpoint = torch.load(model_path, map_location=device)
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
    model.eval()
    
    # Example legal texts to translate
    legal_texts = [
        "pursuant to the provisions herein",
        "the party of the first part agrees",
        "notwithstanding the foregoing",
        "in the event that",
        "shall be deemed to be"
    ]
    
    print('\n' + '='*60)
    print('Legal Jargon to Plain English Translation Examples')
    print('='*60 + '\n')
    
    for legal_text in legal_texts:
        # Preprocess
        text = preprocess_text(legal_text)
        
        # Convert to indices
        indices = src_vocab.sentence_to_indices(text)
        if len(indices) == 0:
            continue
        
        # Pad if needed
        if len(indices) < 3:
            indices.extend([src_vocab.word2idx[src_vocab.PAD_TOKEN]] * (3 - len(indices)))
        
        # Convert to tensor
        src_tensor = torch.tensor([indices], dtype=torch.long).to(device)
        src_lengths = torch.tensor([len(indices)], dtype=torch.long).to(device)
        
        # Translate
        with torch.no_grad():
            translated_indices, _ = model.translate(
                src_tensor,
                src_lengths,
                max_len=50,
                sos_token=tgt_vocab.word2idx[tgt_vocab.SOS_TOKEN],
                eos_token=tgt_vocab.word2idx[tgt_vocab.EOS_TOKEN]
            )
        
        # Convert to text
        translated_text = tgt_vocab.indices_to_sentence(translated_indices[0].cpu().tolist())
        
        print(f"Legal:    {legal_text}")
        print(f"Plain:    {translated_text}")
        print()

if __name__ == '__main__':
    example_translation()

