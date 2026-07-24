from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import regex

from cs336_basics.pretokenization_example import find_chunk_boundaries

# GPT-2 pre-tokenization pattern
GPT2_PRETOKEN_PATTERN = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

BYTE_TOKENS = tuple(bytes((i,)) for i in range(256))

# Count adjacent pairs in one pre-token.
def count_pairs(word):
    return Counter(zip(word, word[1:]))

# Merge every non-overlapping occurrence of the selected pair into a new token.
# word = (b"t", b"h", b"e"), pair = (b"t", b"h"), return (b"th", b"e")
def merge_pair(word, pair):
    left, right = pair
    merged_token = left + right
    result = []

    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == left and word[i + 1] == right:
            result.append(merged_token)
            i += 2
        else:
            result.append(word[i])
            i += 1
    return tuple(result)

# Split the corpus around special tokens so they are never used for BPE training.
# Ex. text = "Hello<|endoftext|>World", special_tokens = ["<|endoftext|>"], return ["Hello","World"]
def split_special_tokens(text, special_tokens):
    if not special_tokens:
        yield text
        return

    unique_special_tokens = sorted(set(special_tokens), key=len, reverse=True)
    escaped_tokens = []
    for token in unique_special_tokens:
        escaped_token = regex.escape(token)
        escaped_tokens.append(escaped_token)
    pattern_string = "|".join(escaped_tokens)
    special_pattern = regex.compile(pattern_string)

    parts = special_pattern.split(text)
    for part in parts:
        yield part

# Pretokenize one byte range and return its local frequencies.
def pretokenize_chunk(input_path, start, end, special_tokens):
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
    chunk_text = chunk_bytes.decode("utf-8")
    word_counts = Counter()
    for ordinary_text in split_special_tokens(chunk_text, list(special_tokens)):
        for match in GPT2_PRETOKEN_PATTERN.finditer(ordinary_text):
            pretoken_bytes = match.group(0).encode("utf-8")
            word = tuple(BYTE_TOKENS[byte] for byte in pretoken_bytes)
            word_counts[word] += 1
    return word_counts

def pretoken_counts_parallel(input_path, special_tokens, num_workers=None):
    input_path = Path(input_path)
    if num_workers is None:
        num_workers = os.cpu_count() or 1

    num_workers = max(1, num_workers)
    split_token = b"<|endoftext|>"
    with input_path.open("rb") as f:
        chunk_boundaries = find_chunk_boundaries(file=f, desired_num_chunks=num_workers*4, split_special_token=split_token)
    tasks = [(str(input_path), start, end, tuple(special_tokens)) for start, end in zip(chunk_boundaries[:-1], chunk_boundaries[1:]) if start < end]

    total_counts = Counter()
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(pretokenize_chunk,input_path_string, start, end, special_token_tuple) for (input_path_string, start, end, special_token_tuple) in tasks]

        for chunk_index, future in enumerate(futures, start=1):
            partial_counts = future.result()
            total_counts.update(partial_counts)
            print(f"Pretokenized chunk "f"{chunk_index}/{len(futures)}", flush=True)
    return total_counts

# Read the corpus and return frequencies of byte-level pre-tokens.
# Ex. text = "Hello Hello" return (b"H", b"e", b"l", b"l", b"o"):2
def pretoken_counts(input_path, special_tokens):
    text = Path(input_path).read_text(encoding="utf-8")
    word_counts = Counter()
    for ordinary_text in split_special_tokens(text, special_tokens):
        for match in GPT2_PRETOKEN_PATTERN.finditer(ordinary_text):
            pretoken_bytes = match.group(0).encode("utf-8")
            word = tuple(BYTE_TOKENS[byte] for byte in pretoken_bytes)
            word_counts[word] += 1
    return word_counts

# Train a byte-level BPE tokenizer.
def train_bpe(input_path, vocab_size, special_tokens):
    if vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if not isinstance(special_tokens, list):
        raise TypeError("special_tokens must be a list of strings")
    if any(not isinstance(token, str) for token in special_tokens):
        raise TypeError("Every special token must be a string")


    unique_special_tokens = list(dict.fromkeys(special_tokens))
    minimum_vocab_size = 256 + len(unique_special_tokens)
    if vocab_size < minimum_vocab_size:
        raise ValueError( f"vocab_size must be at least {minimum_vocab_size}: " "256 byte tokens plus the special tokens")

    # Initialize vocabulary
    # return vocab: dict[int, bytes]
    # The tokenizer vocabulary, a mapping from int (token ID in the vocabulary) to bytes (token bytes).
    vocab = {}
    for byte_value in range(256):
        vocab[byte_value] = bytes((byte_value,))
    next_token_id = 256
    for special_token in unique_special_tokens:
        vocab[next_token_id] = special_token.encode("utf-8")
        next_token_id += 1

    # Count all adjacent pairs
    t0 = perf_counter()
    word_counts = pretoken_counts_parallel(input_path=input_path, special_tokens=unique_special_tokens, num_workers=4)
    t1 = perf_counter()
    print(f"Pretokenization: {t1 - t0:.2f}s", flush=True)

    pair_counts = Counter()
    pair_to_words = defaultdict(set)

    for word, frequency in word_counts.items():
        local_pair_counts = count_pairs(word)
        for pair, occurrences in local_pair_counts.items():
            pair_counts[pair] += frequency * occurrences
            pair_to_words[pair].add(word)

    t2 = perf_counter()
    print(f"Pair-index initialization: {t2 - t1:.2f}s", flush=True)
    # return merges: list[tuple[bytes, bytes]]
    # A list of BPE merges produced from training. Each list item is a tuple of bytes (<token1>, <token2>),
    # representing that <token1> was merged with <token2>. The merges should be ordered by order of creation.
    merges = []

    # Find the most frequent pair
    while len(vocab) < vocab_size and pair_counts:
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        best_frequency = pair_counts[best_pair]
        if best_frequency <= 0: break

    # Merge the most frequent pair everywhere
        vocab[next_token_id] = best_pair[0] + best_pair[1]
        next_token_id += 1
        merges.append(best_pair)

    # Update statistics
        affected_words = tuple(pair_to_words.get(best_pair, ()))
        transformed_counts = Counter()

        # remove all affected old words
        for old_word in affected_words:
            frequency = word_counts.pop(old_word, None)
            if frequency is None: continue
            old_local_counts = count_pairs(old_word)
            for pair, occurrences in old_local_counts.items():
                pair_counts[pair] -= frequency * occurrences
                words = pair_to_words.get(pair)
                if words is not None:
                    words.discard(old_word)
                    if not words:
                        pair_to_words.pop(pair, None)
                if pair_counts.get(pair, 0) <= 0:
                    pair_counts.pop(pair, None)
            new_word = merge_pair(old_word, best_pair)
            transformed_counts[new_word] += frequency

        # add new words
        for new_word, frequency in transformed_counts.items():
            word_counts[new_word] += frequency
            new_local_counts = count_pairs(new_word)
            for pair, occurrences in new_local_counts.items():
                pair_counts[pair] += frequency * occurrences
                pair_to_words[pair].add(new_word)
    t3 = perf_counter()
    print(f"Merge loop: {t3 - t2:.2f}s", flush=True)
    print(f"Total: {t3 - t0:.2f}s", flush=True)
    return vocab, merges