import warnings
warnings.simplefilter("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
import copy
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from opacus import PrivacyEngine
from tqdm import tqdm

print("=== REAL-WORLD FEDERATED LEARNING PIPELINE ===")

# ==========================================
# 1. BUSINESS ANALYTICS: DATA ENGINEERING
# ==========================================
print("📥 Fetching real-world Credit Risk Dataset from OpenML...")
# Downloading actual banking records (German Credit Data)
credit_data = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
df = credit_data.frame

print("🧹 Cleaning and preprocessing raw data...")
# Separate features (X) and target/label (y)
X_raw = df.drop('class', axis=1)
y_raw = df['class']

# Convert target to binary: 'good' credit = 1, 'bad' credit = 0
y_binary = np.where(y_raw == 'good', 1, 0)

# One-Hot Encode categorical text columns (e.g., converting "Owns Car" to 1s and 0s)
X_encoded = pd.get_dummies(X_raw, drop_first=True)

# Scale numerical columns so the neural network can process them smoothly
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# Convert fully cleaned data into PyTorch Tensors
X_tensor = torch.FloatTensor(X_scaled)
y_tensor = torch.FloatTensor(y_binary).view(-1, 1)

# Dynamically get the number of real features (usually around 48 after encoding)
INPUT_DIM = X_tensor.shape[1]
print(f"✅ Data pipeline complete. Extracted {INPUT_DIM} real financial features per user.")

# Split into global test set and client training sets
X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

test_dataset = TensorDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Partition remaining data among 5 clients
NUM_CLIENTS = 5
client_dataloaders = []
chunk_size = len(X_train) // NUM_CLIENTS

for i in range(NUM_CLIENTS):
    start_idx = i * chunk_size
    end_idx = (i + 1) * chunk_size
    dataset = TensorDataset(X_train[start_idx:end_idx], y_train[start_idx:end_idx])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    client_dataloaders.append(loader)

# ==========================================
# 2. Dynamic Neural Network Architecture
# ==========================================
class RealCreditNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.LayerNorm(64),   # DP-Compliant
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

# Initialize global model with the exact number of real features
global_model = RealCreditNet(input_size=INPUT_DIM)
criterion = nn.BCEWithLogitsLoss()

ROUNDS = 5
LOCAL_EPOCHS = 3
LEARNING_RATE = 0.05
MAX_GRAD_NORM = 1.2
NOISE_MULTIPLIER = 1.0 
DELTA = 1e-3 # Adjusted for real dataset size

# ==========================================
# 3. Secure Client Training (Opacus DP)
# ==========================================
def secure_client_train(global_state_dict, client_loader):
    local_model = RealCreditNet(input_size=INPUT_DIM)
    local_model.load_state_dict(global_state_dict)
    local_model.train()
    
    optimizer = optim.SGD(local_model.parameters(), lr=LEARNING_RATE)
    
    privacy_engine = PrivacyEngine()
    local_model, optimizer, client_loader = privacy_engine.make_private(
        module=local_model,
        optimizer=optimizer,
        data_loader=client_loader,
        noise_multiplier=NOISE_MULTIPLIER,
        max_grad_norm=MAX_GRAD_NORM,
    )

    for epoch in range(LOCAL_EPOCHS):
        for data, target in client_loader:
            optimizer.zero_grad()
            output = local_model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    epsilon = privacy_engine.get_epsilon(DELTA)
    return local_model._module.state_dict(), epsilon

# ==========================================
# 4. The Federated Loop
# ==========================================
print("\n[Server] Commencing Global Federated Training on Real Data...\n")

for round_num in range(1, ROUNDS + 1):
    print(f"--- Round {round_num} / {ROUNDS} ---")
    local_weights_list = []
    epsilons = []

    for client_idx in tqdm(range(NUM_CLIENTS), desc="Training Mobile Clients"):
        secure_weights, eps = secure_client_train(global_model.state_dict(), client_dataloaders[client_idx])
        local_weights_list.append(secure_weights)
        epsilons.append(eps)
    
    print(f"🔒 Privacy Budget Spent This Round: \u03B5 = {epsilons[0]:.2f}")

    # FedAvg
    avg_weights = copy.deepcopy(local_weights_list[0])
    for key in avg_weights.keys():
        for i in range(1, len(local_weights_list)):
            avg_weights[key] += local_weights_list[i][key]
        avg_weights[key] = torch.div(avg_weights[key], len(local_weights_list))
    
    global_model.load_state_dict(avg_weights)

# ==========================================
# 5. Advanced Evaluation
# ==========================================
print("\n=== FINAL GLOBAL MODEL METRICS ===")
global_model.eval()
all_preds, all_targets = [], []

with torch.no_grad():
    for data, target in test_loader:
        output = global_model(data)
        probabilities = torch.sigmoid(output)
        all_preds.extend(probabilities.numpy())
        all_targets.extend(target.numpy())

auc_roc = roc_auc_score(all_targets, all_preds)
binary_preds = [1 if p >= 0.5 else 0 for p in all_preds]

print(f"Global AUC-ROC Score on Real Test Data: {auc_roc:.4f}")
print("\nClassification Report:\n")
print(classification_report(all_targets, binary_preds, target_names=["Default (0)", "Repaid (1)"]))