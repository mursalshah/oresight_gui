import torch

ck = torch.load("models/best_model_7band.pth", map_location="cpu")
state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
print("loaded keys:", len(state))
print("first key:", next(iter(state)))