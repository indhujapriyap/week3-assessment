import torch

# gradient of (w*x + b - t)^2 by hand
w = 1
x = 2
b = 0
t = 10
error = w * x + b - t
handw = 2 * error * x
handb = 2 * error
print("By hand: dw =", handw, ", db =", handb)

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
x = torch.tensor(2.0)
t = torch.tensor(10.0)
f = (w * x + b - t) ** 2
f.backward()
print("Autograd: w.grad =", w.grad.item(), ", b.grad =", b.grad.item())