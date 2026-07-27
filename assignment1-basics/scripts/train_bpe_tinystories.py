from pathlib import Path
from time import perf_counter
import pickle
from cs336_basics.train_bpe import train_bpe

INPUT_PATH = Path("data/TinyStoriesV2-GPT4-train.txt")
OUTPUT_DIR = Path("artifacts/tinystories_bpe")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    vocab, merges = train_bpe(input_path=INPUT_PATH, vocab_size=10000, special_tokens=["<|endoftext|>"])
    elapsed = perf_counter() - start

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Elapsed: {elapsed / 3600:.4f} hours")

    longest_id, longest_token = max(vocab.items(), key=lambda item: len(item[1]))

    print(f"Longest token ID: {longest_id}")
    print(f"Longest token bytes: {longest_token!r}")
    print("Longest token text:", longest_token.decode("utf-8", errors="replace"))

    with open(OUTPUT_DIR / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(OUTPUT_DIR / "merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    print(f"Saved vocabulary to {OUTPUT_DIR / 'vocab.pkl'}")
    print(f"Saved merges to {OUTPUT_DIR / 'merges.pkl'}")

if __name__ == "__main__":
    main()