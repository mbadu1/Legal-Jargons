"""
Data Processing Utilities for Legal Jargon to Plain English Translation
"""

import re
import torch
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import pickle
import os


class Vocabulary:
    """Vocabulary class for managing word-to-index mappings"""
    
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self.word_count = Counter()
        
        # Special tokens
        self.PAD_TOKEN = '<PAD>'
        self.UNK_TOKEN = '<UNK>'
        self.SOS_TOKEN = '<SOS>'
        self.EOS_TOKEN = '<EOS>'
        
        # Add special tokens
        self.add_word(self.PAD_TOKEN)
        self.add_word(self.UNK_TOKEN)
        self.add_word(self.SOS_TOKEN)
        self.add_word(self.EOS_TOKEN)
    
    def add_word(self, word):
        """Add a word to the vocabulary"""
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
    
    def add_sentence(self, sentence):
        """Add all words from a sentence to the vocabulary"""
        for word in sentence.split():
            self.word_count[word] += 1
            self.add_word(word)
    
    def build_vocab(self, sentences, min_freq=2):
        """Build vocabulary from sentences with minimum frequency threshold"""
        # Count words
        for sentence in sentences:
            for word in sentence.split():
                self.word_count[word] += 1
        
        # Add words that meet frequency threshold
        for word, count in self.word_count.items():
            if count >= min_freq:
                self.add_word(word)
    
    def sentence_to_indices(self, sentence, max_len=None):
        """Convert sentence to indices"""
        indices = [self.word2idx.get(word, self.word2idx[self.UNK_TOKEN]) 
                  for word in sentence.split()]
        
        if max_len:
            if len(indices) > max_len:
                indices = indices[:max_len]
            else:
                indices.extend([self.word2idx[self.PAD_TOKEN]] * (max_len - len(indices)))
        
        return indices
    
    def indices_to_sentence(self, indices):
        """Convert indices to sentence"""
        words = []
        for idx in indices:
            if idx == self.word2idx[self.EOS_TOKEN]:
                break
            if idx != self.word2idx[self.PAD_TOKEN]:
                words.append(self.idx2word.get(idx, self.UNK_TOKEN))
        return ' '.join(words)
    
    def __len__(self):
        return len(self.word2idx)
    
    def save(self, filepath):
        """Save vocabulary to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'word_count': dict(self.word_count)
            }, f)
    
    def load(self, filepath):
        """Load vocabulary from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.word2idx = data['word2idx']
            self.idx2word = data['idx2word']
            self.word_count = Counter(data['word_count'])


def preprocess_text(text):
    """
    Preprocess legal text: normalize, clean, and tokenize
    
    Args:
        text: Raw text string
    Returns:
        Preprocessed text string
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s.,!?;:()\-\'"]', '', text)
    
    # Normalize punctuation spacing
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'([.,!?;:])\s*', r'\1 ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


class LegalTranslationDataset(Dataset):
    """Dataset class for legal jargon to plain English pairs"""
    
    def __init__(self, legal_texts, plain_texts, src_vocab, tgt_vocab, max_len=128):
        """
        Args:
            legal_texts: List of legal text sentences
            plain_texts: List of corresponding plain English sentences
            src_vocab: Source vocabulary (legal text)
            tgt_vocab: Target vocabulary (plain English)
            max_len: Maximum sequence length
        """
        self.legal_texts = legal_texts
        self.plain_texts = plain_texts
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.legal_texts)
    
    def __getitem__(self, idx):
        legal_text = self.legal_texts[idx]
        plain_text = self.plain_texts[idx]
        
        # Preprocess
        legal_text = preprocess_text(legal_text)
        plain_text = preprocess_text(plain_text)
        
        # Convert to indices
        legal_indices = self.src_vocab.sentence_to_indices(legal_text, self.max_len)
        plain_indices = self.tgt_vocab.sentence_to_indices(plain_text, self.max_len)
        
        # Add SOS and EOS tokens to target
        plain_indices = [self.tgt_vocab.word2idx[self.tgt_vocab.SOS_TOKEN]] + plain_indices
        if len(plain_indices) < self.max_len:
            plain_indices.append(self.tgt_vocab.word2idx[self.tgt_vocab.EOS_TOKEN])
            # Pad if necessary
            while len(plain_indices) < self.max_len:
                plain_indices.append(self.tgt_vocab.word2idx[self.tgt_vocab.PAD_TOKEN])
        else:
            plain_indices[-1] = self.tgt_vocab.word2idx[self.tgt_vocab.EOS_TOKEN]
        
        return {
            'legal': torch.tensor(legal_indices, dtype=torch.long),
            'plain': torch.tensor(plain_indices, dtype=torch.long),
            'legal_text': legal_text,
            'plain_text': plain_text
        }


def collate_fn(batch):
    """Custom collate function for DataLoader"""
    legal_seqs = [item['legal'] for item in batch]
    plain_seqs = [item['plain'] for item in batch]
    legal_texts = [item['legal_text'] for item in batch]
    plain_texts = [item['plain_text'] for item in batch]
    
    # Pad sequences
    legal_padded = torch.nn.utils.rnn.pad_sequence(legal_seqs, batch_first=True, padding_value=0)
    plain_padded = torch.nn.utils.rnn.pad_sequence(plain_seqs, batch_first=True, padding_value=0)
    
    # Calculate lengths
    legal_lengths = torch.tensor([len(seq) for seq in legal_seqs], dtype=torch.long)
    plain_lengths = torch.tensor([len(seq) for seq in plain_seqs], dtype=torch.long)
    
    return {
        'legal': legal_padded,
        'plain': plain_padded,
        'legal_lengths': legal_lengths,
        'plain_lengths': plain_lengths,
        'legal_texts': legal_texts,
        'plain_texts': plain_texts
    }


def load_data(filepath):
    """
    Load data from file (assumes tab-separated: legal_text\tplain_text)
    
    Args:
        filepath: Path to data file
    Returns:
        legal_texts: List of legal text sentences
        plain_texts: List of plain English sentences
    """
    legal_texts = []
    plain_texts = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) >= 2:
                legal_texts.append(parts[0].strip())
                plain_texts.append(parts[1].strip())
    
    return legal_texts, plain_texts


def create_data_loaders(legal_texts, plain_texts, src_vocab, tgt_vocab, 
                        batch_size=32, max_len=128, train_ratio=0.8, val_ratio=0.1):
    """
    Create train, validation, and test data loaders
    
    Args:
        legal_texts: List of legal text sentences
        plain_texts: List of plain English sentences
        src_vocab: Source vocabulary
        tgt_vocab: Target vocabulary
        batch_size: Batch size
        max_len: Maximum sequence length
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
    Returns:
        train_loader, val_loader, test_loader
    """
    # Split data
    total = len(legal_texts)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    
    train_legal = legal_texts[:train_end]
    train_plain = plain_texts[:train_end]
    val_legal = legal_texts[train_end:val_end]
    val_plain = plain_texts[train_end:val_end]
    test_legal = legal_texts[val_end:]
    test_plain = plain_texts[val_end:]
    
    # Create datasets
    train_dataset = LegalTranslationDataset(train_legal, train_plain, src_vocab, tgt_vocab, max_len)
    val_dataset = LegalTranslationDataset(val_legal, val_plain, src_vocab, tgt_vocab, max_len)
    test_dataset = LegalTranslationDataset(test_legal, test_plain, src_vocab, tgt_vocab, max_len)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    return train_loader, val_loader, test_loader

