"""Обучение регрессии команд по демонстрациям для случайных точек пространства."""

from torch import nn

from scene import here, np, torch


class Waypoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.tensor([0.70, 0, 0.225]))
        self.register_buffer(
            "home", torch.tensor([0.0, 0.6, 0.0, -1.6, 0.0, 2.7, 0.78])
        )
        self.net = nn.Sequential(
            nn.Linear(3, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 7),
        )

    def forward(self, p):
        return self.net((p - self.center) * 5) + self.home


def fit():
    from adaptive import label

    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    points = rng.uniform([0.50, -0.20, 0.23], [0.90, 0.20, 0.43], (12000, 3))
    points[:6000, 2] = rng.choice([0.03, 0.135, 0.15], 6000)
    labels = []
    for i, point in enumerate(points):
        labels.append(label(point))
        if i % 2000 == 0:
            print("labels", i)
    x = torch.tensor(points, dtype=torch.float32)
    y = torch.tensor(np.stack(labels), dtype=torch.float32)
    ix = torch.randperm(len(x))
    train, valid = ix[1000:], ix[:1000]
    net = Waypoints()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.00001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=300, eta_min=0.00002
    )
    for epoch in range(300):
        for batch in train[torch.randperm(len(train))].split(512):
            diff = net(x[batch]) - y[batch]
            loss = torch.sqrt(diff.square() + 0.001**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if (epoch + 1) % 25 == 0:
            with torch.no_grad():
                err = (net(x[valid]) - y[valid]).abs()
                print(
                    epoch + 1,
                    "validation MAE",
                    err.mean().item(),
                    "p95",
                    torch.quantile(err, 0.95).item(),
                )
                torch.save(net.state_dict(), here / "waypoints.pt")


class LearnedPlanner:
    def __init__(self):
        self.model = Waypoints()
        self.model.load_state_dict(torch.load(here / "waypoints.pt", weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, box, goal):
        xyz = np.stack([box + [0, 0, 0.105], box, box + [0, 0, 0.12], goal])
        return self.model(torch.tensor(xyz, dtype=torch.float32)).numpy()


if __name__ == "__main__":
    from expert import Policy, evaluate

    fit()
    evaluate(Policy(LearnedPlanner()), range(100, 150), "learned_dev", True)
