"""
Training Script for Legal Jargon to Plain English Translation Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
import os
import argparse
from tqdm import tqdm
import json

from models.encoder_decoder import LegalToPlainEnglish
from utils.data_processing import (
    Vocabulary, load_data, create_data_loaders, 
    preprocess_text
)


def train_epoch(model, train_loader, criterion, optimizer, device, clip_grad=1.0):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc='Training')
    
    for batch in progress_bar:
        legal = batch['legal'].to(device)
        plain = batch['plain'].to(device)
        legal_lengths = batch['legal_lengths'].to(device)
        plain_lengths = batch['plain_lengths'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(legal, legal_lengths, plain, plain_lengths, teacher_forcing_ratio=0.5)
        
        # Reshape for loss calculation
        outputs = outputs[:, 1:].reshape(-1, outputs.size(2))  # Remove SOS token
        targets = plain[:, 1:].reshape(-1)  # Remove SOS token
        
        # Calculate loss (ignore padding tokens)
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        clip_grad_norm_(model.parameters(), clip_grad)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / num_batches


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating'):
            legal = batch['legal'].to(device)
            plain = batch['plain'].to(device)
            legal_lengths = batch['legal_lengths'].to(device)
            plain_lengths = batch['plain_lengths'].to(device)
            
            # Forward pass
            outputs = model(legal, legal_lengths, plain, plain_lengths, teacher_forcing_ratio=0.0)
            
            # Reshape for loss calculation
            outputs = outputs[:, 1:].reshape(-1, outputs.size(2))
            targets = plain[:, 1:].reshape(-1)
            
            # Calculate loss
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description='Train Legal Jargon Translation Model')
    parser.add_argument('--data_path', type=str, required=True, help='Path to training data file')
    parser.add_argument('--output_dir', type=str, default='./checkpoints', help='Output directory for checkpoints')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--embedding_dim', type=int, default=256, help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--max_len', type=int, default=128, help='Maximum sequence length')
    parser.add_argument('--min_freq', type=int, default=2, help='Minimum word frequency for vocabulary')
    parser.add_argument('--clip_grad', type=float, default=1.0, help='Gradient clipping value')
    parser.add_argument('--save_every', type=int, default=5, help='Save checkpoint every N epochs')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f'Using device: {device}')
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    vocab_dir = os.path.join(args.output_dir, 'vocabularies')
    os.makedirs(vocab_dir, exist_ok=True)
    
    # Load data
    print('Loading data...')
    legal_texts, plain_texts = load_data(args.data_path)
    print(f'Loaded {len(legal_texts)} sentence pairs')
    
    # Build vocabularies
    print('Building vocabularies...')
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    
    src_vocab.build_vocab(legal_texts, min_freq=args.min_freq)
    tgt_vocab.build_vocab(plain_texts, min_freq=args.min_freq)
    
    print(f'Source vocabulary size: {len(src_vocab)}')
    print(f'Target vocabulary size: {len(tgt_vocab)}')
    
    # Save vocabularies
    src_vocab.save(os.path.join(vocab_dir, 'src_vocab.pkl'))
    tgt_vocab.save(os.path.join(vocab_dir, 'tgt_vocab.pkl'))
    
    # Create data loaders
    print('Creating data loaders...')
    train_loader, val_loader, test_loader = create_data_loaders(
        legal_texts, plain_texts, src_vocab, tgt_vocab,
        batch_size=args.batch_size, max_len=args.max_len
    )
    
    # Initialize model
    print('Initializing model...')
    model = LegalToPlainEnglish(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embedding_dim=args.embedding_dim,
        encoder_hidden_dim=args.hidden_dim,
        decoder_hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=src_vocab.word2idx[src_vocab.PAD_TOKEN])
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    print('Starting training...')
    for epoch in range(1, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, args.clip_grad)
        train_losses.append(train_loss)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'src_vocab_size': len(src_vocab),
                'tgt_vocab_size': len(tgt_vocab),
                'model_config': {
                    'embedding_dim': args.embedding_dim,
                    'hidden_dim': args.hidden_dim,
                    'num_layers': args.num_layers,
                    'dropout': args.dropout
                }
            }, os.path.join(args.output_dir, 'best_model.pt'))
            print(f'Saved best model (val_loss: {val_loss:.4f})')
        
        # Periodic checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pt'))
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print('\nTraining completed!')
    print(f'Best validation loss: {best_val_loss:.4f}')


if __name__ == '__main__':
    main()

