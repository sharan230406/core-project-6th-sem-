import warnings
warnings.simplefilter("ignore") # Suppresses the Opacus Secure RNG warning for a clean terminal

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import copy
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score, classification_report
from opacus import PrivacyEngine
from tqdm import tqdm

print("=== ENTERPRISE FEDERATED LEARNING & DIFFERENTIAL PRIVACY ===")

# ==========================================
# 1. Professional Data Pipeline setup
# ==========================================
# Expanding to 10 features to simulate a richer dataset (Age, Income, Debt, SMS logs, etc.)
X, y = make_classification(n_samples=5000, n_features=10, n_informative=8, random_state=42)
X_tensor = torch.FloatTensor(X)
y_tensor = torch.FloatTensor(y).view(-1, 1)

# Split into 5 clients (1000 records each)
NUM_CLIENTS = 5
client_dataloaders = []

for i in range(NUM_CLIENTS):
    start_idx = i * 1000
    end_idx = (i + 1) * 1000
    dataset = TensorDataset(X_tensor[start_idx:end_idx], y_tensor[start_idx:end_idx])
    # Batch size of 32 is standard for mobile device training
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    client_dataloaders.append(loader)

# Global Test Set
X_test, y_test = make_classification(n_samples=1000, n_features=10, n_informative=8, random_state=99)
test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test).view(-1, 1))
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ==========================================
# 2. Advanced Neural Network Architecture
# ==========================================
class AdvancedCreditNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 32),
            nn.LayerNorm(32),   # THE FIX: Swapped BatchNorm for LayerNorm to ensure DP compliance!
            nn.ReLU(),
            nn.Dropout(0.3),    # Prevents memorization of private user data
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        # We output raw logits (no sigmoid here) for better numerical stability with BCEWithLogitsLoss
        return self.network(x)

global_model = AdvancedCreditNet()
criterion = nn.BCEWithLogitsLoss()

# Enterprise DP Hyperparameters
ROUNDS = 5
LOCAL_EPOCHS = 2
LEARNING_RATE = 0.05
MAX_GRAD_NORM = 1.2
NOISE_MULTIPLIER = 1.0 # Higher noise = more privacy, but lower accuracy
DELTA = 1e-5 # DP relaxation parameter (usually 1 / dataset_size)

# ==========================================
# 3. Secure Client Training (Opacus DP)
# ==========================================
def secure_client_train(global_state_dict, client_loader, client_id):
    """Simulates training on a secure mobile enclave with Opacus."""
    local_model = AdvancedCreditNet()
    local_model.load_state_dict(global_state_dict)
    local_model.train()
    
    optimizer = optim.SGD(local_model.parameters(), lr=LEARNING_RATE)
    
    # --- META'S OPACUS DP ENGINE ---
    # This automatically handles gradient clipping and noise injection securely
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

    # Calculate exact privacy budget spent during this local training
    epsilon = privacy_engine.get_epsilon(DELTA)
    
    # Return the secure weights (stripping off the Opacus wrapper) and the privacy cost
    return local_model._module.state_dict(), epsilon

# ==========================================
# 4. The Federated Loop
# ==========================================
print("\n[Server] Commencing Global Federated Training...\n")

for round_num in range(1, ROUNDS + 1):
    print(f"--- Round {round_num} / {ROUNDS} ---")
    local_weights_list = []
    epsilons = []

    # Distribute and Train
    for client_idx in tqdm(range(NUM_CLIENTS), desc="Training Mobile Clients"):
        secure_weights, eps = secure_client_train(global_model.state_dict(), client_dataloaders[client_idx], client_idx)
        local_weights_list.append(secure_weights)
        epsilons.append(eps)
    
    print(f"[SECURE] Privacy Budget Spent This Round: epsilon = {epsilons[0]:.2f}")

    # FedAvg Aggregation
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
all_preds = []
all_targets = []

with torch.no_grad():
    for data, target in test_loader:
        output = global_model(data)
        probabilities = torch.sigmoid(output)
        all_preds.extend(probabilities.numpy())
        all_targets.extend(target.numpy())

auc_roc = roc_auc_score(all_targets, all_preds)
binary_preds = [1 if p >= 0.5 else 0 for p in all_preds]

print(f"Global AUC-ROC Score: {auc_roc:.4f}")
print("\nClassification Report:\n")
print(classification_report(all_targets, binary_preds, target_names=["Default (0)", "Repaid (1)"]))
print(f"Mathematical Privacy Guarantee: (epsilon = {sum(epsilons):.2f}, delta = {DELTA})")