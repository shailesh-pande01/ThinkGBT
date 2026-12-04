# data/training

Empty on purpose. `python -m thinkgbt.data.prepare` writes `train_bits_v0.1.pt` (uint8 bit
tensor [N, 1024] plus lengths and response_start = 288) and `stats.json` here. Only these 0/1
tensors are ever fed to the model.
