@echo off
echo Starting Federated Learning Simulation...
cd Federated_Credit_Project

echo Starting Server...
start cmd /k "python server_app.py"

echo Waiting for Server to start...
timeout /t 3

echo Starting Client 1...
start cmd /k "python client_app.py --client_id 1"

echo Starting Client 2...
start cmd /k "python client_app.py --client_id 2"

echo All processes started in new windows!
