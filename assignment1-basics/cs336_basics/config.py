from dataclasses import dataclass, field
from typing import Optional

@dataclass
class DataConfig:
    train_data_path: str = "artifacts/tokenized_data/tinystories_train_tokens.bin"
    val_data_path: str = "artifacts/tokenized_data/tinystories_valid_tokens.bin"
    np_dtype: str = "uint16"
    context_length: int = 256
    device: str = "auto"

@dataclass
class ModelConfig:
    vocab_size: int = 10000
    d_model: int = 512
    d_ff: int = 1344
    num_heads: int = 16
    num_layers: int = 4
    rope_theta: float = 10000.0

@dataclass
class OptimizerConfig:
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 500
    cosine_cycle_iters: int = 10000

    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 1e-2
    grad_clip: float = 1.0

@dataclass
class TrainingConfig:
    batch_size: int = 32
    max_steps: int = 6_000
    log_interval: int = 1
    eval_interval: int = 100
    eval_batches: int = 10
    checkpoint_interval: int = 1000

    checkpoint_dir: str = "checkpoints"
    resume_from: Optional[str] = None
    seed: int = 0

@dataclass
class WandbConfig:
    enable: bool = True
    project: str = "cs336-transformer"
    run_name: Optional[str] = None

@dataclass
class TrainConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

def get_default_config():
    return TrainConfig()