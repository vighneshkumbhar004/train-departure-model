import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import os
from typing import List, Dict, Optional, Tuple
from sklearn.metrics import accuracy_score
import scipy.stats as stats


# Constants
MAX_TRAINS = 8
TRAIN_TYPES = ["express", "local", "freight", "regional"]
INPUT_PER_TRAIN = len(TRAIN_TYPES) + 7  # Type one-hot + 7 features
HIDDEN_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TrainPriorityModel(nn.Module):
    def __init__(self, input_per_train: int, hidden_dim: int = 256):
        super(TrainPriorityModel, self).__init__()
        
        # Feature extraction for each train
        self.train_encoder = nn.Sequential(
            nn.Linear(input_per_train, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Context-aware processing with attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim // 2, 
            num_heads=4, 
            batch_first=True
        )
        
        # Final scoring
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 4, 1)
        )
        
    def forward(self, x, mask=None):
        # x shape: (batch_size, MAX_TRAINS, INPUT_PER_TRAIN)
        batch_size, num_trains, _ = x.shape
        
        # Encode each train independently
        encoded = self.train_encoder(x)  # (batch_size, num_trains, hidden_dim//2)
        
        # Apply attention to capture interactions between trains
        # Use mask to ignore padding
        if mask is not None:
            # Convert mask to attention mask format
            attn_mask = (mask == 0).bool()  # True for positions to mask
            attn_output, _ = self.attention(
                encoded, encoded, encoded, 
                key_padding_mask=attn_mask
            )
        else:
            attn_output, _ = self.attention(encoded, encoded, encoded)
        
        # Score each train based on its features and context
        scores = self.scorer(attn_output).squeeze(-1)  # (batch_size, num_trains)
        
        # Apply mask to scores (set padding to very low value)
        if mask is not None:
            scores = scores * mask + (1 - mask) * (-1e9)
        
        return scores

def save_model(model: nn.Module, filepath: str):
    """Save model to file"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_per_train': INPUT_PER_TRAIN,
            'hidden_dim': HIDDEN_DIM
        }
    }, filepath)

def load_model(filepath: str) -> nn.Module:
    """Load model from file"""
    checkpoint = torch.load(filepath, map_location=DEVICE)
    
    model = TrainPriorityModel(
        input_per_train=checkpoint['model_config']['input_per_train'],
        hidden_dim=checkpoint['model_config']['hidden_dim']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    
    return model

def train_model(model, train_loader, val_loader, epochs=100, learning_rate=1e-4):
    """Train the model with given data loaders"""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for features, scores, masks in train_loader:
            features, scores, masks = features.to(DEVICE), scores.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            pred_scores = model(features, masks)
            
            # Compute pairwise ranking loss
            loss = compute_ranking_loss(pred_scores, scores, masks)
            
            if loss > 0:
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, scores, masks in val_loader:
                features, scores, masks = features.to(DEVICE), scores.to(DEVICE), masks.to(DEVICE)
                pred_scores = model(features, masks)
                loss = compute_ranking_loss(pred_scores, scores, masks)
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_model(model, "best_" + "train_priority_model.pth")
        
        if epoch % 10 == 0:
            pairwise_acc, spearman_corr = evaluate_ranking(model, val_loader)
            print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, "
                f"Val Loss = {avg_val_loss:.4f}, "
                f"Pairwise Acc = {pairwise_acc:.3f}, "
                f"Spearman = {spearman_corr:.3f}")

    
    return train_losses, val_losses

def compute_ranking_loss(pred_scores, true_scores, masks):
    """Compute pairwise ranking loss"""
    loss = 0
    batch_size = pred_scores.size(0)
    
    for i in range(batch_size):
        valid_mask = masks[i].bool()
        if valid_mask.sum() <= 1:
            continue
            
        valid_pred = pred_scores[i][valid_mask]
        valid_true = true_scores[i][valid_mask]
        
        # Pairwise ranking loss
        n_valid = valid_pred.size(0)
        for j in range(n_valid):
            for k in range(j+1, n_valid):
                if valid_true[j] > valid_true[k]:
                    loss += torch.clamp(0.1 - (valid_pred[j] - valid_pred[k]), min=0)
                elif valid_true[k] > valid_true[j]:
                    loss += torch.clamp(0.1 - (valid_pred[k] - valid_pred[j]), min=0)
    
    return loss / batch_size if batch_size > 0 else torch.tensor(0.0)

def evaluate_ranking(model, data_loader):
    """Evaluate ranking quality using pairwise accuracy and Spearman correlation"""
    model.eval()
    all_true_ranks = []
    all_pred_ranks = []
    correct_pairs = 0
    total_pairs = 0

    with torch.no_grad():
        for features, scores, masks in data_loader:
            features, scores, masks = features.to(DEVICE), scores.to(DEVICE), masks.to(DEVICE)
            pred_scores = model(features, masks)

            for i in range(features.size(0)):
                valid_mask = masks[i].bool()
                true = scores[i][valid_mask].cpu().numpy()
                pred = pred_scores[i][valid_mask].cpu().numpy()

                if len(true) > 1:
                    # Pairwise accuracy
                    for j in range(len(true)):
                        for k in range(j+1, len(true)):
                            if true[j] == true[k]:
                                continue
                            total_pairs += 1
                            if (true[j] > true[k] and pred[j] > pred[k]) or \
                               (true[k] > true[j] and pred[k] > pred[j]):
                                correct_pairs += 1

                    # Collect for rank correlation
                    all_true_ranks.extend(true)
                    all_pred_ranks.extend(pred)

    pairwise_acc = correct_pairs / total_pairs if total_pairs > 0 else 0.0
    spearman_corr, _ = stats.spearmanr(all_true_ranks, all_pred_ranks)

    return pairwise_acc, spearman_corr
