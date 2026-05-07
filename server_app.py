import os
import sys

if __name__ == "__main__":
    os.chdir("Federated_Credit_Project")
    # Using python.exe to execute the actual file
    os.system(f'"{sys.executable}" server_app.py {" ".join(sys.argv[1:])}')
