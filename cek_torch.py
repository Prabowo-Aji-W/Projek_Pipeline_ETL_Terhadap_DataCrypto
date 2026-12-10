"""Cek cepat: apakah PyTorch dan LSTM siap dipakai. Jalankan: python cek_torch.py"""
import time
try:
    import torch
    from torch import nn
except Exception as e:
    raise SystemExit(f"GAGAL import torch: {e}\nPasang ulang di env baru (lihat langkah di chat).")
print("torch", torch.__version__)
net = nn.LSTM(7, 32, batch_first=True)
x = torch.randn(256, 24, 7)
t = time.time()
for _ in range(20):
    net(x)[0].sum().backward()
print(f"OK. 20 langkah LSTM = {time.time()-t:.2f} dtk")