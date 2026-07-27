from __future__ import annotations
from pathlib import Path
from time import perf_counter
import random
import numpy as np

from cs336_basics.tokenizer import Tokenizer

TINYSTORIES_TRAIN = Path("data/TinyStoriesV2-GPT4-train.txt")
TINYSTORIES_VALID = Path("data/TinyStoriesV2-GPT4-valid.txt")
OWT_TRAIN = Path("data/owt_train.txt")
OWT_VALID = Path("data/owt_valid.txt")
TINYSTORIES_VOCAB = Path("artifacts/tinystories_bpe/vocab.pkl")
TINYSTORIES_MERGES = Path("artifacts/tinystories_bpe/merges.pkl")
OWT_VOCAB = Path("artifacts/owt_bpe/vocab.pkl")
OWT_MERGES = Path("artifacts/owt_bpe/merges.pkl")
OUTPUT_DIR = Path("artifacts/tokenized_data")
DOCUMENT_SEPARATOR = "<|endoftext|>"

# Load the trained TinyStories and OWT tokenizers
def load_tokenizers():
    tinystories_tokenizer = Tokenizer.from_files(TINYSTORIES_VOCAB, TINYSTORIES_MERGES, special_tokens=[DOCUMENT_SEPARATOR])
    owt_tokenizer = Tokenizer.from_files(OWT_VOCAB, OWT_MERGES, special_tokens=[DOCUMENT_SEPARATOR])
    return tinystories_tokenizer, owt_tokenizer

# Split document boundaries and sample documents
def sample_documents(input_path, number_of_documents, seed=336):
    documents = []
    text = input_path.read_text(encoding="utf-8")
    raw_documents = text.split(DOCUMENT_SEPARATOR)
    for document in raw_documents:
        if document.strip():
            documents.append(document)
    random_generator = random.Random(seed)
    return random_generator.sample(documents, number_of_documents)

# Compute UTF-8 bytes per produced token over several documents
def compression_ratio(tokenizer, documents):
    total_bytes, total_tokens = 0, 0
    for document in documents:
        document_bytes = document.encode("utf-8")
        token_ids = tokenizer.encode(document)
        total_bytes += len(document_bytes)
        total_tokens += len(token_ids)

    if total_tokens == 0:
        raise ValueError("Cannot compute ratio with zero tokens")
    ratio = total_bytes / total_tokens
    return ratio, total_bytes, total_tokens

# Measure tokenizer throughput in bytes per secon
def benchmark_throughput(tokenizer, documents, repetitions=3):
    benchmark_text = DOCUMENT_SEPARATOR.join(documents)
    total_bytes_per_run = len(benchmark_text.encode("utf-8"))

    # Warm up run to reduce one-time initialization effects
    tokenizer.encode(benchmark_text)
    start = perf_counter()
    for _ in range(repetitions):
        tokenizer.encode(benchmark_text)
    elapsed = perf_counter() - start
    processed_bytes = total_bytes_per_run * repetitions
    bytes_per_second = processed_bytes / elapsed
    return bytes_per_second, elapsed, processed_bytes

# Estimate the time needed to tokenize a dataset of a given size
def estimate_pile_time(bytes_per_second, pile_size_gb=825):
    pile_bytes = pile_size_gb * 10 ** 9
    seconds = pile_bytes / bytes_per_second
    hours = seconds / 3600
    return seconds, hours

# Stream-tokenize a text file and save token IDs as uint16
def encode_file_to_uint16(tokenizer, input_path, output_path, chunk_tokens=1000000):
    output_path = output_path.with_suffix(".bin")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = np.empty(chunk_tokens, dtype=np.uint16)
    buffered = 0
    total_tokens = 0
    total_input_bytes = 0
    start = perf_counter()

    with (input_path.open("r", encoding="utf-8") as input_file, output_path.open("wb") as output_file):
        for line_number, line in enumerate(input_file, start=1):
            total_input_bytes += len(line.encode("utf-8"))
            for token_id in tokenizer.encode(line):
                if not 0 <= token_id <= np.iinfo(np.uint16).max:
                    raise ValueError(f"Token ID {token_id} cannot fit in uint16")

                buffer[buffered] = token_id
                buffered += 1
                total_tokens += 1
                if buffered == chunk_tokens:
                    buffer.tofile(output_file)
                    buffered = 0

            if line_number % 10_000 == 0:
                elapsed = perf_counter() - start
                speed = total_input_bytes / elapsed
                print(f"{input_path.name}: ", f"{line_number:,} lines, ", f"{total_input_bytes / 1e6:,.1f} MB, ", f"{total_tokens:,} tokens, ", f"{speed / 1e6:,.2f} MB/s", flush=True)
        if buffered:
            buffer[:buffered].tofile(output_file)
    elapsed = perf_counter() - start

    print(f"Saved {total_tokens:,} uint16 tokens to {output_path} ", f"in {elapsed / 60:.2f} minutes", flush=True)

#  Sample 10 documents from TinyStories and OpenWebText（in-domain and cross-domain）. Using trained TinyS-tories and OpenWebText tokenizers
#  (10K and 32K vocabulary size, respectively), encode these sampled documents into integer IDs.
def run_compression_experiments(tinystories_tokenizer, owt_tokenizer):
    tinystories_documents = sample_documents(TINYSTORIES_VALID, 10, 336)
    owt_documents = sample_documents(OWT_VALID, 10, 336)
    # in-domain compression
    tiny_ratio, tiny_bytes, tiny_tokens = compression_ratio(tinystories_tokenizer, tinystories_documents)
    owt_ratio, owt_bytes, owt_tokens = compression_ratio(owt_tokenizer, owt_documents)
    # cross-domain compression
    cross_ratio, cross_bytes, cross_tokens = compression_ratio(tinystories_tokenizer, owt_documents)
    print("\nPart (a): in-domain compression")
    print(f"TinyStories tokenizer on TinyStories: ", f"{tiny_ratio:.4f} bytes/token ", f"({tiny_bytes:,} bytes, {tiny_tokens:,} tokens)")
    print(f"OWT tokenizer on OWT: ", f"{owt_ratio:.4f} bytes/token ", f"({owt_bytes:,} bytes, {owt_tokens:,} tokens)")
    print("\nPart (b): cross-domain compression")
    print(f"TinyStories tokenizer on OWT: ", f"{cross_ratio:.4f} bytes/token ", f"({cross_bytes:,} bytes, {cross_tokens:,} tokens)")
    difference = cross_ratio - owt_ratio
    relative_change = (difference / owt_ratio * 100)
    print(f"Difference from OWT tokenizer: ", f"{difference:+.4f} bytes/token ", f"({relative_change:+.2f}%)")

# Estimate the throughput of tokenizer: to tokenize the Pile dataset (825GB of text)
def run_throughput_experiment(tokenizer):
    documents = sample_documents(OWT_VALID, 10, 336)
    bytes_per_second, elapsed, processed_bytes = (benchmark_throughput(tokenizer, documents, 3))
    seconds, hours = estimate_pile_time(bytes_per_second, 825)
    print("\nPart (c): throughput")
    print(f"Processed {processed_bytes:,} bytes in ", f"{elapsed:.4f} seconds")
    print(f"Throughput: {bytes_per_second:,.2f} bytes/s")
    print(f"Estimated time for 825 GB: ", f"{hours:.2f} hours ", f"({seconds / 86400:.2f} days)")

# encode the respective training and development datasets into a sequence of integer token IDs.
def run_serialization_experiment(tinystories_tokenizer, owt_tokenizer):
    encode_file_to_uint16(tinystories_tokenizer, TINYSTORIES_TRAIN, OUTPUT_DIR / "tinystories_train_tokens.bin")
    encode_file_to_uint16(tinystories_tokenizer, TINYSTORIES_VALID, OUTPUT_DIR / "tinystories_valid_tokens.bin")
    encode_file_to_uint16(owt_tokenizer, OWT_TRAIN, OUTPUT_DIR / "owt_train_tokens.bin")
    encode_file_to_uint16(owt_tokenizer, OWT_VALID, OUTPUT_DIR / "owt_valid_tokens.bin")

def debug_owt_tokenizer(owt_tokenizer):
    print("\n=== OWT tokenizer sanity check ===")
    vocab_size = len(owt_tokenizer.vocab)
    merge_count = len(owt_tokenizer.merges)
    minimum_id = min(owt_tokenizer.vocab)
    maximum_id = max(owt_tokenizer.vocab)
    print("Vocabulary size:", vocab_size)
    print("Number of merges:", merge_count)
    print("Minimum token ID:", minimum_id)
    print("Maximum token ID:", maximum_id)
    print("Token IDs contiguous:", set(owt_tokenizer.vocab) == set(range(vocab_size)))

    if 30000 in owt_tokenizer.vocab:
        print("Token 30000 bytes:", repr(owt_tokenizer.vocab[30000]))

    text = sample_documents(OWT_VALID, 1, 336)[0]
    encoded = owt_tokenizer.encode(text)
    decoded = owt_tokenizer.decode(encoded)
    byte_count = len(text.encode("utf-8"))
    token_count = len(encoded)

    print("\n=== One sampled OWT document ===")
    print("UTF-8 bytes:", byte_count)
    print("Tokens:", token_count)
    print("Bytes/token:", byte_count / token_count)
    print("Decode matches input:", decoded == text)

def main() -> None:
    tinystories_tokenizer, owt_tokenizer = load_tokenizers()
    debug_owt_tokenizer(owt_tokenizer)

    run_compression_experiments(tinystories_tokenizer, owt_tokenizer)
    run_throughput_experiment(owt_tokenizer)
    run_serialization_experiment(tinystories_tokenizer, owt_tokenizer,)

if __name__ == "__main__":
    main()