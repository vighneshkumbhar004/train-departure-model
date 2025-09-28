# 🚆 Train Priority Prediction Model

This project is built for **Smart India Hackathon (SIH)** and focuses on predicting train priorities using a machine learning model trained on custom data.  

---

## 📂 Project Structure

- **`data_utils.py`** → Helper functions for data processing & utilities.  
- **`train_from_json.py`** → Script to train the model from JSON data. Updates the trained model.  
- **`complete_trained_model.py`** → Main trained model code used for making predictions.  
- **`predict_priority.py`** → Script where train details are uploaded, and priorities are predicted.  
- **`predict_my_trains.py`** → Final interface/script to test predictions for multiple trains.  
- **`best_train_priority_model.pth`** → Saved trained model (PyTorch).  

---

## ⚙️ Workflow

1. **Training the Model**
   - Run `train_from_json.py` with training data.  
   - This updates and saves the model weights (`best_train_priority_model.pth`).  

2. **Prediction**
   - Use `predict_priority.py` or `predict_my_trains.py`.  
   - Upload train details (priority, attributes, etc.).  
   - Predictions are generated using the `complete_trained_model.py`.  

---

## 🚀 Usage

### 1. Clone the Repository
```bash
git clone https://github.com/vighneshkumbhar004/priority-model-sih.git
cd priority-model-sih

📦 Model Weights: Included in this repo as `best_train_priority_model.pth`