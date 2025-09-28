# train_from_json.py

import json
from torch.utils.data import DataLoader, random_split
from data_utils import TrainDataset
from train_model import TrainPriorityModel, train_model

def main():
    # 1. Load fixed dataset
    with open("1ksynthetic_dataset_cleaned.json") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} samples from 1ksynthetic_dataset_cleaned.json")

    if len(data) < 2:
        print("⚠️ Not enough samples to train. Please add more data or generate synthetic samples.")
        return

    # 2. Convert to TrainDataset
    dataset = TrainDataset(data, augment=True)

    # 3. Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8)

    # 4. Initialize model
    INPUT_PER_TRAIN = 11  # 4 train types (one-hot) + 7 numeric features
    model = TrainPriorityModel(input_per_train=INPUT_PER_TRAIN)

    # 5. Train model
    train_losses, val_losses = train_model(
        model,
        train_loader,
        val_loader,
        epochs=50,
        learning_rate=1e-4
    )

    print("✅ Training complete. Best model saved as best_train_priority_model.pth")

if __name__ == "__main__":
    main()
