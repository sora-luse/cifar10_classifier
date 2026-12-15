from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 2
    learning_rate: float = 1e-3
    momentum: float = 0.9
    seed: int = 42
