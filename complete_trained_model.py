# use_trained_model.py

import torch
import json
import numpy as np
from data_utils import encode_train_features, decode_predictions
from train_model import TrainPriorityModel, load_model, DEVICE

def predict_priority(trains_data):
    """
    Predict priority order for a set of trains
    
    Args:
        trains_data: List of train dictionaries (same format as training data)
    
    Returns:
        priority_order: List of indices in priority order (highest first)
        scores: Raw scores from the model
    """
    # Load the trained model
    model = load_model("best_train_priority_model.pth")
    model.eval()  # Set to evaluation mode
    
    # Encode the input features
    features, mask = encode_train_features(trains_data)
    
    # Convert to tensor and add batch dimension
    features_tensor = torch.FloatTensor(features).unsqueeze(0).to(DEVICE)
    mask_tensor = torch.FloatTensor(mask).unsqueeze(0).to(DEVICE)
    
    # Make prediction
    with torch.no_grad():
        raw_scores = model(features_tensor, mask_tensor)
    
    # Convert to numpy and remove batch dimension
    scores_np = raw_scores.cpu().numpy()[0]
    
    # Decode to get priority order
    priority_order = decode_predictions(scores_np, mask)
    
    return priority_order, scores_np

def pretty_print_prediction(trains_data, priority_order, scores):
    """
    Display the prediction results in a readable format
    """
    print("\n" + "="*80)
    print("TRAIN PRIORITY PREDICTION RESULTS")
    print("="*80)
    
    # Create a mapping from original index to train info
    train_info = {}
    for i, train in enumerate(trains_data):
        if i < len(trains_data) and not train.get("is_padding", False):
            train_info[i] = {
                'id': train.get('id', f'Train_{i+1}'),
                'type': train.get('type', 'unknown'),
                'delay': train.get('delay', 0),
                'passengers': train.get('passengers', 0),
                'platform': train.get('platform', 0),
                'score': scores[i] if i < len(scores) else 0
            }
    
    print(f"\nFound {len(priority_order)} trains to prioritize:")
    print("-" * 80)
    
    for rank, original_idx in enumerate(priority_order):
        train = train_info.get(original_idx, {})
        print(f"#{rank+1:2d} → Train ID: {train.get('id', 'N/A'):10} "
              f"| Type: {train.get('type', 'unknown'):8} "
              f"| Delay: {train.get('delay', 0):5.1f} min "
              f"| Passengers: {train.get('passengers', 0):4} "
              f"| Platform: {train.get('platform', 0):2} "
              f"| Score: {train.get('score', 0):.3f}")

# Example usage
if __name__ == "__main__":
    # Example 1: Create sample data
    sample_trains = [
        {
            "id": "T1",
            "type": "express",
            "rel_arrival": 5.0,
            "rel_departure": 15.0,
            "delay": 2.0,
            "passengers": 200,
            "platform": 1
        },
        {
            "id": "T2", 
            "type": "local",
            "rel_arrival": -3.0,
            "rel_departure": 8.0,
            "delay": 10.0,
            "passengers": 80,
            "platform": 5
        },
        {
            "id": "T3",
            "type": "freight",
            "rel_arrival": 15.0,
            "rel_departure": 45.0,
            "delay": 25.0,
            "passengers": 0,
            "platform": 5
        }
    ]
    
    print("Using trained model to predict priority...")
    priority_order, scores = predict_priority(sample_trains)
    pretty_print_prediction(sample_trains, priority_order, scores)
    
    # Example 2: Load from JSON file
    print("\n\n" + "="*80)
    print("LOADING FROM JSON FILE EXAMPLE")
    print("="*80)
    
    try:
        with open("1ksynthetic_dataset_cleaned.json", "r") as f:
            all_data = json.load(f)
        
        # Use the first sample from the dataset
        if len(all_data) > 0:
            sample_from_file = all_data[0]["trains"]
            print(f"\nLoaded sample with {len(sample_from_file)} trains from JSON file")
            
            priority_order, scores = predict_priority(sample_from_file)
            pretty_print_prediction(sample_from_file, priority_order, scores)
            
    except FileNotFoundError:
        print("JSON file not found. Using sample data only.")