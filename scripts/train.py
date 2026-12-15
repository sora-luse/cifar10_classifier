import json
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.optim as optim

from cifar10_classifier.config import TrainConfig
from cifar10_classifier.data import get_dataloaders
from cifar10_classifier.model import SimpleCNN
from cifar10_classifier.seed import set_seed
from cifar10_classifier.train_eval import evaluate, train_one_epoch


def main() -> None:
    cfg = TrainConfig()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_dataloaders(
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        download=True,
    )

    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum)

    history: list[dict[str, float | int]] = []
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_acc = evaluate(model, test_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "test_acc": test_acc})
        print(f"Epoch {epoch}/{cfg.epochs} - loss: {train_loss:.4f}, test_acc: {test_acc:.4f}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = cfg.output_dir / "metrics.json"
    serializable_cfg = {k: str(v) if hasattr(v, "__fspath__") else v for k, v in asdict(cfg).items()}
    with result_path.open("w", encoding="utf-8") as f:
        json.dump({"config": serializable_cfg, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
