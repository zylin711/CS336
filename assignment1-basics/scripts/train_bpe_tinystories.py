from pathlib import Path
from time import perf_counter
from cs336_basics.train_bpe import train_bpe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "TinyStoriesV2-GPT4-train.txt"

def main():
    start = perf_counter()
    vocab, merges = train_bpe(input_path=INPUT_PATH, vocab_size=10000, special_tokens=["<|endoftext|>"])
    elapsed = perf_counter() - start
    special = {b"<|endoftext|>"}

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Elapsed: {elapsed:.2f} seconds")

    ordinary_vocab = {}
    for token_id, token in vocab.items():
        if token not in special:
            ordinary_vocab[token_id] = token
    longest_id, longest_token = max(ordinary_vocab.items(),key=lambda item: len(item[1]))

    print(f"Longest token ID: {longest_id}")
    print(f"Longest token bytes: {longest_token!r}")
    print("Longest token text:", longest_token.decode("utf-8", errors="replace"))

if __name__ == "__main__":
    main()