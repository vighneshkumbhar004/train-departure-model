import numpy as np
import random
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta

# Constants
MAX_TRAINS = 8
TRAIN_TYPES = ["express", "local", "freight", "regional"]
SEED = 42

# Set random seeds for reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def parse_time(value):
    """Convert HH:MM string to minutes since midnight, or keep numeric as-is."""
    if isinstance(value, str) and ":" in value:
        try:
            h, m = map(int, value.split(":"))
            return h * 60 + m
        except:
            return 0.0
    try:
        return float(value)
    except:
        return 0.0

def encode_train_features(trains: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode train features into a fixed-size matrix
    
    Args:
        trains: List of train dictionaries with features
        
    Returns:
        features: Matrix of shape (MAX_TRAINS, INPUT_PER_TRAIN)
        mask: Binary mask indicating which positions are actual trains
    """
    INPUT_PER_TRAIN = len(TRAIN_TYPES) + 7  # Type one-hot + 7 features
    features = np.zeros((MAX_TRAINS, INPUT_PER_TRAIN), dtype=np.float32)
    mask = np.zeros(MAX_TRAINS, dtype=np.float32)
    
    for i in range(min(len(trains), MAX_TRAINS)):
        train = trains[i]
        
        # Type one-hot encoding
        type_emb = np.zeros(len(TRAIN_TYPES), dtype=np.float32)
        if train.get("is_padding", False) or all(v == 0 for v in [train.get("delay", 0), train.get("passengers", 0)]):
            # Leave all features as zeros for padding
            mask[i] = 0.0
            continue
        
        # Normalize numerical features safely
        rel_arrival = parse_time(train.get("rel_arrival", 0.0))
        rel_departure = parse_time(train.get("rel_departure", 30.0))

        rel_arrival = min(max(rel_arrival / 60.0, -0.25), 1.0)   # -15 to 60 mins
        rel_departure = min(rel_departure / 120.0, 1.0)          # 0 to 120 mins
        delay = min(float(train.get("delay", 0.0)) / 30.0, 2.0)  # 0 to 30+ mins
        passengers = np.log1p(float(train.get("passengers", 50))) / 10.0  # Log scale
        platform = float(train.get("platform", 0)) / 20.0        # 0 to 20 platforms
        
        # Derived features
        urgency = max(0.0, 1.0 - rel_departure)  # Higher if departure is soon
        impact = passengers * (1.0 + delay)      # Combination of passengers and delay
        
        # Combine all features
        features[i] = np.concatenate([
            type_emb,
            [rel_arrival, rel_departure, delay, passengers, platform, urgency, impact]
        ])
        
        # Mark this position as having a real train
        mask[i] = 1.0
    
    return features, mask


def decode_predictions(scores: np.ndarray, mask: np.ndarray) -> List[int]:
    """
    Convert model scores to priority order
    
    Args:
        scores: Array of scores from model
        mask: Binary mask indicating valid trains
        
    Returns:
        List of indices representing priority order (highest first)
    """
    # Get indices of valid trains
    valid_indices = np.where(mask > 0.5)[0]
    
    # Sort valid trains by score (descending)
    sorted_indices = valid_indices[np.argsort(-scores[valid_indices])]
    
    return sorted_indices.tolist()

def generate_synthetic_data(num_samples: int = 10000) -> List[Dict]:
    """
    Generate synthetic training data with realistic train scenarios
    """
    data = []
    
    for _ in range(num_samples):
        # Random number of trains (3 to MAX_TRAINS)
        n_trains = random.randint(3, MAX_TRAINS)
        trains = []
        
        # Generate base time for scenario consistency
        base_time = datetime.now()
        
        for i in range(n_trains):
            # Weighted random selection of train type
            ttype = random.choices(
                TRAIN_TYPES, 
                weights=[0.4, 0.3, 0.2, 0.1],  # express, local, freight, regional
                k=1
            )[0]
            
            # Generate realistic features based on train type
            if ttype == "express":
                rel_arrival = random.uniform(-10, 20)  # Often on time or slightly early/late
                rel_departure = random.uniform(5, 30)  # Short stops
                delay = max(0, random.gauss(2, 5))     # Usually small delays
                passengers = int(random.gauss(200, 50))  # Many passengers
                platform = random.randint(1, 5)        # Usually main platforms
                
            elif ttype == "local":
                rel_arrival = random.uniform(-15, 30)
                rel_departure = random.uniform(2, 15)
                delay = max(0, random.gauss(5, 8))
                passengers = int(random.gauss(100, 30))
                platform = random.randint(5, 15)
                
            elif ttype == "freight":
                rel_arrival = random.uniform(-30, 60)
                rel_departure = random.uniform(20, 120)
                delay = max(0, random.gauss(15, 10))
                passengers = 0  # No passengers
                platform = random.randint(15, 20)  # Usually side platforms
                
            else:  # regional
                rel_arrival = random.uniform(-10, 25)
                rel_departure = random.uniform(10, 40)
                delay = max(0, random.gauss(3, 6))
                passengers = int(random.gauss(150, 40))
                platform = random.randint(1, 10)
            
            trains.append({
                "id": f"T{i+1}",
                "type": ttype,
                "rel_arrival": rel_arrival,
                "rel_departure": rel_departure,
                "delay": delay,
                "passengers": max(0, passengers),
                "platform": platform
            })
        
        # Generate priority scores (simulate expert decision)
        scores = calculate_priority_scores(trains)
        data.append({"trains": trains, "scores": scores})
    
    return data

def calculate_priority_scores(trains: List[Dict]) -> List[float]:
    """
    Calculate priority scores based on train characteristics
    """
    scores = []
    for train in trains:
        # Base score
        score = 1.0
        
        # Type priority
        type_weights = {"express": 3.0, "regional": 2.5, "local": 1.5, "freight": 1.0}
        score += type_weights[train["type"]]
        
        # Passenger impact
        score += np.log1p(train["passengers"]) / 5.0
        
        # Temporal urgency (trains leaving soon get priority)
        score += 2.0 * max(0, 1.0 - (train["rel_departure"] / 60.0))
        
        # Delay penalty (highly delayed trains might get priority to reduce cascade effects)
        score += min(train["delay"] / 10.0, 2.0)
        
        # Platform priority (main platforms might need to be cleared first)
        if train["platform"] <= 5:
            score += 0.5
        
        scores.append(score)
    
    # Convert to probabilities with softmax
    scores = np.exp(scores) / np.sum(np.exp(scores))
    return scores.tolist()

class TrainDataset(Dataset):
    def __init__(self, data, augment: bool = True):
        self.features = []
        self.scores = []
        self.masks = []
        
        for item in data:
            features, mask = encode_train_features(item["trains"])
            scores = item["scores"]
            
            # Pad scores to MAX_TRAINS length
            # In the __init__ method of TrainDataset class, replace the score padding part with:
            padded_scores = np.zeros(MAX_TRAINS, dtype=np.float32)
            if len(scores) <= MAX_TRAINS:
                padded_scores[:len(scores)] = scores
            else:
                # If there are more scores than MAX_TRAINS, truncate
                padded_scores = scores[:MAX_TRAINS]
            
            self.features.append(features)
            self.scores.append(padded_scores)
            self.masks.append(mask)
            
            # Data augmentation
            if augment and random.random() < 0.5:
                # Feature noise injection
                noisy_features = features + np.random.normal(0, 0.05, features.shape)
                self.features.append(noisy_features)
                self.scores.append(padded_scores)
                self.masks.append(mask)
                
            if augment and random.random() < 0.3 and np.sum(mask) > 1:
                # Train order permutation
                valid_indices = np.where(mask > 0.5)[0]
                permuted_indices = np.random.permutation(valid_indices)

                # Create new order while keeping padding at the end
                valid_set = set(valid_indices.tolist())

                new_order = np.concatenate([
                    permuted_indices,
                    [i for i in range(len(mask)) if i not in valid_set]
                ]).astype(int)


                permuted_features = features[new_order]
                permuted_scores = padded_scores[new_order]

                self.features.append(permuted_features)
                self.scores.append(permuted_scores)
                self.masks.append(mask)
        
        self.features = np.stack(self.features)
        self.scores = np.stack(self.scores)
        self.masks = np.stack(self.masks)
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.features[idx]),
            torch.FloatTensor(self.scores[idx]),
            torch.FloatTensor(self.masks[idx])
        )
