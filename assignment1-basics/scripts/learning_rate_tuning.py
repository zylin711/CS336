import torch
from cs336_basics.optimizer import SGD

def run_experiment(lr: float, steps: int = 10):
    torch.manual_seed(0)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=lr)
    losses = []

    for _ in range(steps):
        opt.zero_grad()
        loss = (weights ** 2).mean()
        losses.append(loss.item())
        loss.backward()
        opt.step()
    print(f"lr={lr:g}")
    print(losses)

if __name__ == "__main__":
    for lr in [1, 1e1, 1e2, 1e3]:
        run_experiment(lr, steps=10)