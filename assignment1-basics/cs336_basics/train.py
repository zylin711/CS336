import argparse
import math
import os
import time

import numpy as np
import torch
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from cs336_basics.transformer import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.data_loading import get_batch
from cs336_basics.utils import cross_entropy, gradient_clipping, learning_rate_schedule
from cs336_basics.check_pointing import load_checkpoint, save_checkpoint

def parse_args():
    parser = argparse.ArgumentParser(description="Train a Transformer language model")

    # Model
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--context_len", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    # Optimizer
    parser.add_argument("--max_lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--warm_up_it", type=int, default=500)
    parser.add_argument("--cosine_it", type=int, default=10000)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)

    # Training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_steps", type=int, default=6000)
    parser.add_argument("--val_interval", type=int, default=100)
    parser.add_argument("--val_batches", type=int, default=10)
    parser.add_argument("--save_intervals", type=int, default=1000)
    parser.add_argument("--log_intervals", type=int, default=1)

    parser.add_argument("--save_ckp_path", type=str, default="./checkpoints")
    parser.add_argument("--resume_ckp", type=str, default=None)

    # Data
    parser.add_argument("--train_data_path", type=str, required=True)
    parser.add_argument("--val_data_path", type=str, required=True)
    parser.add_argument("--data_dtype", type=str, choices=["uint16", "uint32", "int32", "int64"], default="uint16")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="auto")

    # Wandb and Others
    parser.add_argument("--wandb_project", type=str, default="cs336-transformer")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    return parser.parse_args()

def validate_args(args: argparse.Namespace):
    positive_integer_args = {
        "vocab_size": args.vocab_size,
        "d_model": args.d_model,
        "d_ff": args.d_ff,
        "context_len": args.context_len,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "train_steps": args.train_steps,
        "log_intervals": args.log_intervals,
        "val_interval": args.val_interval,
        "val_batches": args.val_batches,
        "save_intervals": args.save_intervals,
    }

    for name, value in positive_integer_args.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, but got {value}")

    if args.d_model % args.num_heads != 0:
        raise ValueError(f"d_model={args.d_model} must be divisible by num_heads={args.num_heads}")

    head_dim = args.d_model // args.num_heads
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim={head_dim} must be even when using RoPE")

    if args.max_lr < 0 or args.min_lr < 0:
        raise ValueError("Learning rates must be non-negative")

    if args.min_lr > args.max_lr:
        raise ValueError(f"min_lr={args.min_lr} must not exceed max_lr={args.max_lr}")

    if args.warm_up_it < 0:
        raise ValueError(f"warm_up_it must be non-negative, got, {args.warm_up_it}")

    if args.cosine_it <= args.warm_up_it:
        raise ValueError(f"cosine_it must be greater than warm_up_it, but got cosine_it={args.cosine_it} and, warm_up_it={args.warm_up_it}")

    if not 0.0 <= args.beta1 < 1.0:
        raise ValueError(f"beta1 must be in [0, 1), got {args.beta1}")

    if not 0.0 <= args.beta2 < 1.0:
        raise ValueError(f"beta2 must be in [0, 1), got {args.beta2}")

    if args.eps <= 0:
        raise ValueError(f"eps must be positive, got {args.eps}")

    if args.weight_decay < 0:
        raise ValueError(f"weight_decay must be non-negative, got {args.weight_decay}")

def get_device(device_arg: str):
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_numpy_dtype(name: str):
    mapping = {"uint16": np.uint16, "uint32": np.uint32, "int32": np.int32, "int64": np.int64}
    return np.dtype(mapping[name])

def get_dataset_memmap(path: str, dtype):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    dtype = np.dtype(dtype)
    num_bytes = os.path.getsize(path)
    if num_bytes == 0:
        raise ValueError(f"Data file is empty: {path}")
    if num_bytes % dtype.itemsize != 0:
        raise ValueError(f"File size {num_bytes} is not divisible by dtype item size {dtype.itemsize}: {path}")
    num_tokens = num_bytes // dtype.itemsize
    return np.memmap(path, dtype=dtype, mode="r", shape=(num_tokens,))

def validate_dataset(dataset: np.ndarray, dataset_name: str, context_len: int):
    if len(dataset) <= context_len:
        raise ValueError(f"Dataset {dataset_name} contains {len(dataset)}, but only {context_len} tokens.")

def compute_loss(model: torch.nn.Module, input_ids: torch.Tensor, target_ids: torch.Tensor):
    logits = model(input_ids)
    logits_flat = logits.reshape(-1,logits.size(-1))
    targets_flat = target_ids.reshape(-1)
    return cross_entropy(logits_flat, targets_flat)

@torch.no_grad()
def evaluate(model: torch.nn.Module, val_data: np.ndarray, batch_size: int, context_len: int, val_batches: int, device: str):
    was_training = model.training
    model.eval()
    try:
        losses = []
        for _ in range(val_batches):
            input_ids, target_ids = get_batch(dataset=val_data, batch_size=batch_size, context_length=context_len, device=device)
            loss = compute_loss(model, input_ids, target_ids)
            losses.append(loss.item())
        return float(np.mean(losses))
    finally:
        model.train(was_training)

def safe_perplexity(loss: float):
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")

def set_random_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    args = parse_args()
    use_wandb = not args.no_wandb
    if use_wandb and wandb is None:
        raise ImportError("wandb is not installed.")
    set_random_seeds(args.seed)

    # Setup device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Initialize wandb
    if use_wandb:
        wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
        print(f"Wandb initialized: {wandb.run.name}")

    # Create checkpoint directory
    os.makedirs(args.save_ckp_path, exist_ok=True)
    best_checkpoint_path = os.path.join(args.save_ckp_path, "checkpoint_best.pt")

    # Load datasets
    data_dtype = get_numpy_dtype(args.data_dtype)
    train_data = get_dataset_memmap(args.train_data_path, dtype=data_dtype)
    val_data = get_dataset_memmap(args.val_data_path, dtype=data_dtype)
    validate_dataset(train_data, "Training dataset", args.context_len)
    validate_dataset(val_data, "Validation dataset", args.context_len)
    print(f"Train data size: {len(train_data):,} tokens")
    print(f"Val data size: {len(val_data):,} tokens")

    # Initialize model
    model = TransformerLM(vocab_size=args.vocab_size, context_length=args.context_len, num_layers=args.num_layers, d_model=args.d_model, num_heads=args.num_heads, theta=args.rope_theta, d_ff=args.d_ff, device=device)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model initialized with {total_params:,} parameters")

    # Initialize optimizer
    optimizer = AdamW(model.parameters(), lr=args.max_lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay)

    # Resume from checkpoint
    start_iter = 0
    if args.resume_ckp is not None:
        if not os.path.isfile(args.resume_ckp):
            raise FileNotFoundError(f"Checkpoint not found: {args.resume_ckp}")
        print(f"Resuming from checkpoint: {args.resume_ckp}")
        start_iter = load_checkpoint(args.resume_ckp, model, optimizer)
        print(f"Resumed after {start_iter} completed steps")

    if start_iter < 0:
        raise ValueError(f"Checkpoint contains invalid iteration: {start_iter}")
    if start_iter > args.train_steps:
        raise ValueError(f"Checkpoint iteration {start_iter} exceeds train_steps={args.train_steps}")

    # Log model info to wandb
    if use_wandb:
        wandb.log({'model/total_parameters': total_params}, step=start_iter)

    # Training loop
    model.train()
    recent_losses = []
    best_val_loss = float("inf")
    last_log_time = time.perf_counter()
    last_log_step = start_iter

    # Create progress bar
    progress_bar = tqdm(range(start_iter, args.train_steps), desc="Training", initial=start_iter, total=args.train_steps)
    for iter_num in progress_bar:

        # Schedule learning rate
        learning_rate = learning_rate_schedule(t=iter_num, max_learning_rate=args.max_lr, min_learning_rate=args.min_lr, warmup_iters=args.warm_up_it, cosine_cycle_iters=args.cosine_it)
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

        # Sample batch
        input_ids, target_ids = get_batch(dataset=train_data, batch_size=args.batch_size, context_length=args.context_len, device=device)

        # Forward and Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(model, input_ids, target_ids)
        loss.backward()
        if args.clip_grad_norm > 0:
            gradient_clipping(model.parameters(), args.clip_grad_norm)
        optimizer.step()

        # Track loss
        completed_step = iter_num + 1
        current_loss = loss.item()
        recent_losses.append(loss.item())
        if len(recent_losses) > 100:
            recent_losses.pop(0)
        metrics: dict[str, float] = {}

        # Training Logging
        if completed_step % args.log_intervals == 0:
            avg_loss = float(np.mean(recent_losses))
            perplexity = safe_perplexity(avg_loss)
            current_time = time.perf_counter()
            elapsed_time = current_time - last_log_time
            steps_since_log = completed_step - last_log_step
            tokens_per_second = (steps_since_log *  args.batch_size * args.context_len) / elapsed_time
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "avg_loss": f"{avg_loss:.4f}", "ppl": f"{perplexity:.2f}", "lr": f"{learning_rate:.2e}", "tok/s": f"{tokens_per_second:.1f}"})
            metrics.update({"train/loss": current_loss, "train/avg_loss": avg_loss, "train/perplexity": perplexity, "train/learning_rate": learning_rate, "train/tokens_per_second": (tokens_per_second)})
            last_log_time = current_time
            last_log_step = completed_step

        # Validation
        if completed_step % args.val_interval == 0:
            avg_val_loss = evaluate(model=model, val_data=val_data, batch_size=args.batch_size, context_len=args.context_len, val_batches=args.val_batches, device=device)
            val_perplexity = safe_perplexity(avg_val_loss)
            tqdm.write(f"Validation step={completed_step} | "f"loss={avg_val_loss:.4f} | "f"ppl={val_perplexity:.2f}")
            metrics.update({"val/loss": avg_val_loss, "val/perplexity": val_perplexity})

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                save_checkpoint(model, optimizer, completed_step, best_checkpoint_path)
                tqdm.write(f"Best checkpoint saved: {best_checkpoint_path}, val_loss={best_val_loss:.4f}")

        # Log once per step
        if use_wandb and metrics:
            wandb.log(metrics, step=completed_step)

        # Periodic checkpoint
        if completed_step % args.save_intervals == 0:
            checkpoint_path = os.path.join(args.save_ckp_path, f"checkpoint_{completed_step}.pt")
            save_checkpoint(model, optimizer, completed_step, checkpoint_path)
            tqdm.write(f"Checkpoint saved: {checkpoint_path}")

    progress_bar.close()

    # Final checkpoint
    final_checkpoint_path = os.path.join(args.save_ckp_path, f"checkpoint_final_{args.train_steps}.pt")
    save_checkpoint(model, optimizer, args.train_steps, final_checkpoint_path)
    print(f"Final checkpoint saved: {final_checkpoint_path}")
    print("Training completed!")

    # Finish wandb
    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    main()