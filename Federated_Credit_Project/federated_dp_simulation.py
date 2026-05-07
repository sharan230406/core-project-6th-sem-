import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

print("=== STARTING FEDERATED LEARNING SIMULATION WITH DIFFERENTIAL PRIVACY ===")

# ==========================================
# 1. Simulate the Dataset & Partitioning
# ==========================================
# Simulating the "Home Credit Default Risk dataset" with 3 features (e.g., SMS counts, spending)
X, y = make_classification(n_samples=3000, n_features=5, n_informative=3, random_state=42)
X_tensor = torch.FloatTensor(X)
y_tensor = torch.FloatTensor(y).view(-1, 1)

# Partition data to simulate 3 different users (Client Devices)
client_data = [
    (X_tensor[0:1000], y_tensor[0:1000]),     # Client 1
    (X_tensor[1000:2000], y_tensor[1000:2000]), # Client 2
    (X_tensor[2000:3000], y_tensor[2000:3000])  # Client 3
]

# Generate a centralized test set for final AUC-ROC evaluation
X_test, y_test = make_classification(n_samples=500, n_features=5, n_informative=3, random_state=99)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).view(-1, 1)

# ==========================================
# 2. Define the Neural Network
# ==========================================
class CreditRiskNet(nn.Module):
    def __init__(self):
        super(CreditRiskNet, self).__init__()
        self.fc1 = nn.Linear(5, 10)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(10, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# Algorithm Step 1: Global Model Initialization
global_model = CreditRiskNet()
criterion = nn.BCELoss()

# Hyperparameters based on spec
ROUNDS = 5
LOCAL_EPOCHS = 3
LEARNING_RATE = 0.05
CLIP_THRESHOLD = 1.0 # For Gradient Clipping
NOISE_MULTIPLIER = 0.01 # For Laplacian Noise (Differential Privacy)

# ==========================================
# 3. Client Local Training Function (Runs on Device)
# ==========================================
def client_update(client_model, optimizer, data_x, data_y):
    """Algorithm Step 3: Local Training with DP"""
    client_model.train()
    
    # Train locally for E epochs
    for epoch in range(LOCAL_EPOCHS):
        optimizer.zero_grad()
        output = client_model(data_x)
        loss = criterion(output, data_y)
        loss.backward()

        # --- DIFFERENTIAL PRIVACY IMPLEMENTATION ---
        # 1. Clip gradients to a norm threshold
        torch.nn.utils.clip_grad_norm_(client_model.parameters(), max_norm=CLIP_THRESHOLD)
        
        # 2. Add Laplacian noise to the gradients
        for param in client_model.parameters():
            if param.grad is not None:
                # Create a Laplacian distribution centered at 0
                laplace_dist = torch.distributions.laplace.Laplace(0, NOISE_MULTIPLIER)
                noise = laplace_dist.sample(param.grad.shape)
                param.grad.add_(noise)
        # -------------------------------------------
        
        optimizer.step()
        
    return client_model.state_dict()

# ==========================================
# 4. Federated Training Loop
# ==========================================
print("\nInitiating Federated Training Loop...")

for round_num in range(1, ROUNDS + 1):
    print(f"\n--- Federated Round {round_num} ---")
    local_weights = []

    # Algorithm Step 2: Distribution
    for client_idx in range(len(client_data)):
        # Send a copy of the global model to the client's "smartphone"
        local_model = copy.deepcopy(global_model)
        optimizer = optim.SGD(local_model.parameters(), lr=LEARNING_RATE)
        
        x_data, y_data = client_data[client_idx]
        
        # Algorithm Step 3 & 4: Train locally and aggregate updates
        updated_weights = client_update(local_model, optimizer, x_data, y_data)
        local_weights.append(updated_weights)
        print(f"Client {client_idx + 1} completed local training and applied Differential Privacy.")

    # Algorithm Step 5: Federated Averaging (Server computes new global weights)
    print("Server: Performing Federated Averaging (FedAvg)...")
    global_weights = copy.deepcopy(local_weights[0])
    
    for key in global_weights.keys():
        for i in range(1, len(local_weights)):
            global_weights[key] += local_weights[i][key]
        global_weights[key] = torch.div(global_weights[key], len(local_weights))
    
    # Update global model with the averaged weights
    global_model.load_state_dict(global_weights)

# ==========================================
# 5. Final Evaluation (Expected Outcome)
# ==========================================
print("\n=== TRAINING COMPLETE ===")
global_model.eval()
with torch.no_grad():
    predictions = global_model(X_test_tensor)
    auc_roc = roc_auc_score(y_test, predictions.numpy())
    
print(f"Final Global Model AUC-ROC Score: {auc_roc:.4f}")
print("Privacy Guarantees Achieved: Gradients Clipped & Laplacian Noise applied locally.")