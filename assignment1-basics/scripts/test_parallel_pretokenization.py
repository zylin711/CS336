from pathlib import Path
from time import perf_counter

from cs336_basics.train_bpe import (pretoken_counts, pretoken_counts_parallel)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "TinyStoriesV2-GPT4-valid.txt"
)

def main():
    special_tokens = ["<|endoftext|>"]

    start = perf_counter()
    sequential = pretoken_counts(
        INPUT_PATH,
        special_tokens,
    )
    sequential_time = perf_counter() - start

    start = perf_counter()
    parallel = pretoken_counts_parallel(
        INPUT_PATH,
        special_tokens,
        num_workers=4,
    )
    parallel_time = perf_counter() - start

    print(f"Sequential time: {sequential_time:.2f}s")
    print(f"Parallel time:   {parallel_time:.2f}s")
    print(f"Sequential entries: {len(sequential)}")
    print(f"Parallel entries:   {len(parallel)}")
    print(f"Identical: {sequential == parallel}")

    assert sequential == parallel

if __name__ == "__main__":
    main()