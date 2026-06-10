import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("is_available:", torch.cuda.is_available(), "count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
	print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
x = torch.randn(2048, 2048, device="cuda:0")
w = torch.randn(2048, 2048, device="cuda:0")
y = x @ w
print("smoke ok:", y.mean().item())
