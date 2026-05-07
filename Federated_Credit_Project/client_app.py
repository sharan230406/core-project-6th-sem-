import io
import time
import requests
import argparse
import warnings
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_classification
from opacus import PrivacyEngine

# Suppress opacus warnings for cleaner output
warnings.simplefilter("ignore")

SERVER_URL = "http://127.0.0.1:5000"

# Advanced Neural Network Architecture (must match server)
class AdvancedCreditNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)

def get_local_data(client_id):
    """Simulate non-IID data distribution for different clients."""
    # Using client_id to seed the generation ensures different clients get different data
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=8, random_state=42 + client_id)
    dataset = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y).view(-1, 1))
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    return loader

def run_client(client_id, rounds=5):
    print("==================================================")
    print(f"      SECURE MOBILE CLIENT NODE (ID: {client_id})      ")
    print("==================================================")
    
    criterion = nn.BCEWithLogitsLoss()
    client_loader = get_local_data(client_id)
    
    LOCAL_EPOCHS = 2
    LEARNING_RATE = 0.05
    MAX_GRAD_NORM = 1.2
    NOISE_MULTIPLIER = 1.0
    DELTA = 1e-5

    for round_num in range(1, rounds + 1):
        print(f"\n--- ROUND {round_num} / {rounds} ---")
        print(f"[Client {client_id}] Waiting for Server Global Model...")
        
        local_model = AdvancedCreditNet()
        
        # 1. Fetch Global Weights (Blocks until server is on the same round)
        while True:
            try:
                response = requests.get(f"{SERVER_URL}/get_weights?round={round_num}")
                if response.status_code == 200:
                    if response.headers.get('content-type') == 'application/json':
                        data = response.json()
                        if data.get("status") == "Training complete":
                            print(f"[Client {client_id}] Training completed by server.")
                            return
                    else:
                        buffer = io.BytesIO(response.content)
                        global_weights = torch.load(buffer, map_location='cpu', weights_only=False)
                        local_model.load_state_dict(global_weights)
                        print(f"[Client {client_id}] Downloaded global model weights successfully.")
                        break
            except requests.exceptions.ConnectionError:
                pass
            time.sleep(2) # Retry if server is down or not ready

        # 2. Local DP Training
        print(f"[Client {client_id}] Starting local secure training (Opacus DP)...")
        local_model.train()
        optimizer = optim.SGD(local_model.parameters(), lr=LEARNING_RATE)
        
        privacy_engine = PrivacyEngine()
        dp_model, dp_optimizer, dp_loader = privacy_engine.make_private(
            module=local_model,
            optimizer=optimizer,
            data_loader=client_loader,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM,
        )

        for epoch in range(LOCAL_EPOCHS):
            for data, target in dp_loader:
                dp_optimizer.zero_grad()
                output = dp_model(data)
                loss = criterion(output, target)
                loss.backward()
                dp_optimizer.step()

        epsilon = privacy_engine.get_epsilon(DELTA)
        print(f"[Client {client_id}] Local training complete. Privacy cost: epsilon = {epsilon:.2f}")

        # 3. Submit updated weights
        print(f"[Client {client_id}] Submitting encrypted weights to Server...")
        secure_weights = dp_model._module.state_dict()
        buffer = io.BytesIO()
        torch.save(secure_weights, buffer)
        buffer_bytes = buffer.getvalue()
        
        files = {'file': ('weights.pth', buffer_bytes, 'application/octet-stream')}
        data = {'client_id': client_id, 'epsilon': epsilon}
        
        while True:
            try:
                response = requests.post(f"{SERVER_URL}/submit_weights", files=files, data=data)
                if response.status_code == 200:
                    print(f"[Client {client_id}] Successfully uploaded weights.")
                    break
            except requests.exceptions.ConnectionError:
                time.sleep(2)

    print("\n==================================================")
    print(f"      CLIENT {client_id} COMPLETED ALL TASKS      ")
    print("==================================================")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Federated Learning Client Node")
    parser.add_argument('--client_id', type=int, required=True, help="Unique ID for this client (e.g., 1 or 2)")
    args = parser.parse_args()
    
    run_client(args.client_id)
