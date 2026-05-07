import os
import sys

if __name__ == "__main__":
    os.chdir("Federated_Credit_Project")
    os.system(f'"{sys.executable}" sdk_api.py {" ".join(sys.argv[1:])}')
