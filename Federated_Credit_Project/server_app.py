import io
import time
import copy
import logging
import torch
import torch.nn as nn
from flask import Flask, request, send_file, jsonify

# Suppress Flask default logging for cleaner terminal output
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__)

print("==================================================")
print("   CENTRAL AGGREGATOR SERVER (TERMINAL 1)   ")
print("==================================================")

# Advanced Neural Network Architecture (must match client)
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

# Global State
global_model = AdvancedCreditNet()
client_submissions = []
current_round = 1
MAX_ROUNDS = 5
EXPECTED_CLIENTS = 2

@app.route('/get_weights', methods=['GET'])
def get_weights():
    global current_round
    req_round = int(request.args.get('round', 1))
    
    # Block client until the server reaches the required round
    while current_round < req_round:
        time.sleep(1)
        
    if current_round > MAX_ROUNDS:
        return jsonify({"status": "Training complete"}), 200

    buffer = io.BytesIO()
    torch.save(global_model.state_dict(), buffer)
    buffer.seek(0)
    return send_file(buffer, mimetype='application/octet-stream', as_attachment=True, download_name='weights.pth')

@app.route('/submit_weights', methods=['POST'])
def submit_weights():
    global current_round, client_submissions, global_model
    
    if current_round > MAX_ROUNDS:
        return jsonify({"status": "Training complete"}), 200

    file = request.files['file']
    client_id = request.form['client_id']
    epsilon = float(request.form['epsilon'])
    
    local_weights = torch.load(file.stream, map_location='cpu', weights_only=False)
    
    client_submissions.append((local_weights, epsilon))
    print(f"[Server] Received weights from Client {client_id}. Privacy cost: epsilon = {epsilon:.2f}")

    # If all expected clients have submitted, aggregate!
    if len(client_submissions) >= EXPECTED_CLIENTS:
        print(f"\n[Server] Aggregating weights for Round {current_round} via FedAvg...")
        
        # FedAvg Algorithm
        avg_weights = copy.deepcopy(client_submissions[0][0])
        for key in avg_weights.keys():
            for i in range(1, len(client_submissions)):
                avg_weights[key] += client_submissions[i][0][key]
            avg_weights[key] = torch.div(avg_weights[key], len(client_submissions))
        
        # Update Global Model
        global_model.load_state_dict(avg_weights)
        
        avg_epsilon = sum(eps for _, eps in client_submissions) / len(client_submissions)
        print(f"[Server] Round {current_round} Complete! Avg privacy cost: epsilon = {avg_epsilon:.2f}\n")
        
        client_submissions = []
        current_round += 1
        
        if current_round > MAX_ROUNDS:
            print("==================================================")
            print("         GLOBAL TRAINING COMPLETE!         ")
            print("==================================================")
            # Typically here we would evaluate the global model on a test set

    return jsonify({"status": "Success"}), 200

if __name__ == '__main__':
    print(f"Waiting for {EXPECTED_CLIENTS} clients to connect...")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
