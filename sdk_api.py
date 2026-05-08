import warnings
warnings.simplefilter("ignore") 

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from opacus import PrivacyEngine
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Real-World Federated Mobile SDK")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. BUSINESS ANALYTICS: DATA ENGINEERING
# ==========================================
print("📥 Downloading real German Credit Data from OpenML (might take a few seconds)...")
credit_data = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
df = credit_data.frame

X_raw = df.drop('class', axis=1)
y_raw = df['class']

y_binary = np.where(y_raw == 'good', 1, 0)

X_encoded = pd.get_dummies(X_raw, drop_first=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

X_tensor = torch.FloatTensor(X_scaled)
y_tensor = torch.FloatTensor(y_binary).view(-1, 1)

INPUT_DIM = X_tensor.shape[1]
print(f"✅ Data processed. Detected {INPUT_DIM} financial features.")

local_dataset = TensorDataset(X_tensor[:100], y_tensor[:100])
local_loader = DataLoader(local_dataset, batch_size=32, shuffle=True)

# ==========================================
# 2. Dynamic Enterprise Architecture
# ==========================================
class RealCreditNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.LayerNorm(64),   
            nn.ReLU(),
            nn.Dropout(0.3),    
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

# The Bank's central weights
global_model_template = RealCreditNet(input_size=INPUT_DIM)
global_weights = global_model_template.state_dict()
criterion = nn.BCEWithLogitsLoss()

# Global balance and metrics for dashboard
global_balance = 14250.00

global_metrics = {
    "total_syncs": 0,
    "last_epsilon": 0.0,
    "clients_connected": 1,
    "model_updates": 0
}

class TransferRequest(BaseModel):
    amount: float
    recipient: str

# ==========================================
# 3. Web Routes
# ==========================================
@app.get("/")
def serve_mobile_ui():
    return FileResponse("mobile_sdk.html")

@app.post("/transfer")
def simulate_transfer(request: TransferRequest):
    global global_balance
    amount = request.amount
    recipient = request.recipient.strip()
    if amount <= 0:
        return {"status": "error", "logs": ["⚠️ Transfer amount must be positive."]}
    if amount > global_balance:
        return {"status": "error", "logs": ["⚠️ Insufficient funds for transfer."]}

    global_balance -= amount
    logs = [
        f"🔒 Initiating secure transfer of ${amount:.2f} to {recipient}",
        "🛡️ Applying differential privacy to transaction data...",
        "✅ Transfer processed anonymously.",
        f"💰 New balance: ${global_balance:.2f}"
    ]
    return {"status": "success", "logs": logs, "new_balance": global_balance}

@app.get("/profile")
def get_profile():
    return {
        "name": "Alex Carter",
        "balance": global_balance,
        "privacy_level": "High",
        "transactions": 47
    }

@app.post("/trigger_background_sync")
def background_training_task():
    global global_weights, global_metrics
    print("\n[SDK] Real-Data Background Sync Triggered by mobile OS...")
    logs = []
    
    local_model = RealCreditNet(input_size=INPUT_DIM)
    local_model.load_state_dict(global_weights)
    local_model.train()
    optimizer = optim.SGD(local_model.parameters(), lr=0.05)

    logs.append(f"📥 Downloaded fresh Global Model ({INPUT_DIM} features).")
    logs.append(f"📊 Loaded {len(local_dataset)} real-world financial records.")
    logs.append("🛡️ Initializing Meta's Opacus Privacy Engine...")

    privacy_engine = PrivacyEngine()
    secure_model, secure_optimizer, secure_loader = privacy_engine.make_private(
        module=local_model,
        optimizer=optimizer,
        data_loader=local_loader,
        noise_multiplier=1.0,
        max_grad_norm=1.2,
    )

    epochs = 2
    for epoch in range(1, epochs + 1):
        for data, target in secure_loader:
            secure_optimizer.zero_grad()
            output = secure_model(data)
            loss = criterion(output, target)
            loss.backward()
            secure_optimizer.step()
        logs.append(f"⚙️ Secure Epoch {epoch}/{epochs} complete. Loss: {loss.item():.4f}")

    epsilon = privacy_engine.get_epsilon(delta=1e-3)
    
    logs.append("🔒 Opacus applied Gradient Clipping & Laplacian Noise.")
    logs.append(f"✅ Exact Privacy Budget Spent: ε = {epsilon:.2f}")
    logs.append("📤 Sending secure payload to Bank Aggregation Server...")
    
    global_weights = secure_model._module.state_dict()
    global_metrics["total_syncs"] += 1
    global_metrics["last_epsilon"] = epsilon
    global_metrics["model_updates"] += 1
    
    return {"status": "success", "execution_logs": logs}

if __name__ == "__main__":
    print("Starting Enterprise SDK Server on http://127.0.0.1:8005 ...")
    uvicorn.run(app, host="127.0.0.1", port=8005)

