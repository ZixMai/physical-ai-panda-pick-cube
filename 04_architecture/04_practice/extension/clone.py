"""Обучение актора исходной формы с учителем на синтетических командах сервопривода."""

import copy

from torch import nn

from learn import LearnedPlanner
from scene import evaluate, here, m, torch

home = torch.tensor(m.keyframe("home").ctrl[:7], dtype=torch.float32)


def dist(t):
    return t.norm(dim=1, keepdim=True)


@torch.no_grad()
def examples(model, n):
    start = torch.rand(n, 3) * torch.tensor([0.40, 0.4, 0.0]) + torch.tensor(
        [0.5, -0.2, 0.03]
    )
    target = torch.rand(n, 3) * torch.tensor([0.4, 0.4, 0.2]) + torch.tensor(
        [0.5, -0.2, 0.23]
    )
    pick = model(start)
    top = model(start + torch.tensor([0.0, 0.0, 0.125]))
    end = model(target)
    stage = torch.rand(n, 1)
    u = torch.rand(n, 1)
    # Примеры движения приводов, включая смещения от опорной траектории.
    q = home + u * (top - home)
    q = torch.where(stage > 0.25, top + u * (pick - top), q)
    q = torch.where(stage > 0.45, pick, q)
    q = torch.where(stage > 0.69, pick + u * (end - pick), q)
    q = torch.where(stage > 0.90, end, q)
    q += torch.randn_like(q) * (0.006 + 0.065 * torch.rand(n, 1) ** 3)
    closed = stage > 0.55
    width = torch.where(stage > 0.65, 0.02, 0.02 + 0.02 * torch.rand(n, 1))
    width = torch.where(closed, width, 0.04)
    grip = torch.where(closed, 0.0, 0.04)
    box = torch.where(stage > 0.69, start + u * (target - start), start)
    box = torch.where(stage > 0.90, target, box)
    box += torch.where(closed, 0.005, 0.0001) * torch.randn_like(box)
    # Сначала предпозиция. В конце подхода плавно опускаем кисть.
    mix = ((top[:, 6:7] - q[:, 6:7] - 0.10) / 0.42).clamp(0, 1)
    approach = pick + (top - pick) * mix
    ready = (dist(q - pick) < 0.055) | closed
    carried = closed & (width < 0.0215)
    delta = torch.where(carried, end - q, approach - q)
    span = torch.where(carried, 0.034, 0.045)
    action = (
        delta
        / torch.maximum(dist(delta), torch.where(carried, 0.25, 0.18))
        * span
        / 0.04
    )
    out = torch.cat([action, torch.where(ready, -1.0, 1.0)], 1)
    inp = torch.cat([q, box, target, grip, width], 1)
    return inp, out


def features():
    # Из штатного вектора восстанавливаются команды, xyz куба и цели, привод и раскрытие.
    eye = torch.eye(66)
    return torch.cat(
        [
            eye[:7] + eye[58:65],
            eye[9:12],
            eye[9:12] + eye[49:52],
            eye[7:8] + eye[65:66],
            (eye[7:8] + eye[8:9]) / 2,
        ]
    )


def export(net, mu, scale, name):
    # Перенос линейного преобразования признаков в первый слой без правок inference.py.
    weights = copy.deepcopy(net.state_dict())
    weights["0.bias"] -= weights["0.weight"] @ (mu / scale)
    weights["0.weight"] = (weights["0.weight"] / scale) @ features()
    torch.save(weights, here / (name + ".pt"))


def train():
    torch.manual_seed(321)
    model = LearnedPlanner().model
    x, y = examples(model, 10000)
    mu, scale = x.mean(0), x.std(0).clamp_min(0.01)
    net = nn.Sequential(
        nn.Linear(15, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 8),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    iters = 6000
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.00003)
    for it in range(1, iters + 1):
        a, b = examples(model, 512)
        pred = net((a - mu) / scale)
        loss = (pred[:, :7] - b[:, :7]).square().mean() + 0.04 * (
            pred[:, 7] - b[:, 7]
        ).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if it % 1000 == 0:
            with torch.no_grad():
                error = (net((x - mu) / scale) - y).abs()
                print(
                    it,
                    "joint MAE",
                    error[:, :7].mean().item(),
                    "grip abs error < 1",
                    ((error[:, 7] < 1).float().mean()).item(),
                )
                export(net, mu, scale, "clone")


def actor():
    net = nn.Sequential(
        nn.Linear(66, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 8),
    )
    net.load_state_dict(torch.load(here / "clone.pt", weights_only=True))
    return lambda x: net(x["state"])


if __name__ == "__main__":
    train()
    evaluate(actor(), range(100, 120), "clone_dev", True)
