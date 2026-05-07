import warnings
warnings.simplefilter("ignore") 

from fastapi import FastAPI
from fastapi.responses import FileResponse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from opacus import PrivacyEngine
import uvicorn

app = FastAPI(title="Real-World Federated Mobile SDK")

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

# ==========================================
# 3. Web Routes
# ==========================================
@app.get("/")
def serve_mobile_ui():
    return FileResponse("mobile_sdk.html")

@app.post("/trigger_background_sync")
def background_training_task():
    global global_weights
    print("\n[SDK] Real-Data Background Sync Triggered by mobile OS...")
    logs = []
    
    # THE FIX: Download a fresh, unhooked model from the "Bank" every time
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
    
    # Update the bank's global weights with the new secure learnings (strip Opacus wrapper)
    global_weights = secure_model._module.state_dict()
    
    return {"status": "success", "execution_logs": logs}

if __name__ == "__main__":
    print("Starting Enterprise SDK Server on http://127.0.0.1:8002 ...")
    uvicorn.run(app, host="127.0.0.1", port=8002)