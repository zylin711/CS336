from __future__ import annotations
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass
import heapq
import os
import regex

from cs336_basics.pretokenization_example import find_chunk_boundaries

# Store the GPT-2 pre-tokenization pattern, each worker can compile its own refex instance.
GPT2_PRETOKEN_PATTERN_STRING = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
GPT2_PRETOKEN_PATTERN = regex.compile(GPT2_PRETOKEN_PATTERN_STRING)

# Cache 256 one-byte tokens
BYTE_TOKENS = tuple(bytes((byte_value,)) for byte_value in range(256))

# Each worker process stores its own compiled regex
WORKER_PATTERN = None

# Compile the GPT-2 regex once when each worker process starts.
def initialize_pretokenization_worker():
    global WORKER_PATTERN
    WORKER_PATTERN = regex.compile(GPT2_PRETOKEN_PATTERN_STRING)

# Count adjacent token pairs inside one pre-token.
# Input example:  (b"t", b"h", b"e", b"t", b"h")
# Output example: {(b"t", b"h"): 2, (b"h", b"e"): 1, (b"e", b"t"): 1}
def count_pairs(word):
    return Counter(zip(word, word[1:]))

# Merge every non-overlapping occurrence of one token pair inside a word.
# Input example:  word=(b"t", b"h", b"e"), pair=(b"t", b"h")
# Output example: (b"th", b"e")
def merge_pair(word, pair):
    left, right = pair
    merged_token = left + right
    result = []
    index = 0
    while index < len(word):
        if index + 1 < len(word) and word[index] == left and word[index + 1] == right:
            result.append(merged_token)
            index += 2
        else:
            result.append(word[index])
            index += 1
    return tuple(result)

# Split text around special tokens so they are never used for BPE training.
# Input example:  text="Hello<|endoftext|>World", special_tokens=["<|endoftext|>"]
# Output example: yields "Hello", then "World"
def split_special_tokens(text, special_tokens):
    if not special_tokens:
        yield text
        return

    unique_special_tokens = sorted(set(special_tokens), key=len, reverse=True)
    # Escape regex metacharacters
    escaped_tokens = []
    for token in unique_special_tokens:
        escaped_token = regex.escape(token)
        escaped_tokens.append(escaped_token)
    pattern_string = "|".join(escaped_tokens)
    special_pattern = regex.compile(pattern_string)

    parts = special_pattern.split(text)
    for part in parts:
        yield part

# Pre-tokenize one file chunk and count each pre-token as a compact bytes key.
# Input example:  ("data.txt", 0, 1000, ("<|endoftext|>",))
# Output example: {b"Hello": 2, b" world": 1, b"!": 3}
def pretokenize_chunk_bytes(task):
    input_path, start, end, special_tokens = task
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
    chunk_text = chunk_bytes.decode("utf-8")
    byte_counts = {}
    # Remove special tokens before running ordinary pre-tokenization.
    for ordinary_text in split_special_tokens(chunk_text, list(special_tokens)):
        for match in WORKER_PATTERN.finditer(ordinary_text):
            pretoken = match.group(0).encode("utf-8")
            byte_counts[pretoken] = (byte_counts.get(pretoken, 0) + 1)
    return byte_counts

# Pre-tokenize an entire file serially while keeping pre-tokens as bytes.
# Input example:  input_path="data.txt", special_tokens=["<|endoftext|>"]
# Output example: Counter({b" the": 10, b"cat": 3})
def pretoken_counts_serial_bytes(input_path, special_tokens):
    text = Path(input_path).read_text(encoding="utf-8")
    byte_counts = Counter()
    for ordinary_text in split_special_tokens(text, special_tokens):
        for match in GPT2_PRETOKEN_PATTERN.finditer(ordinary_text):
            byte_counts[match.group(0).encode("utf-8")] += 1
    return byte_counts

# Pre-tokenize a corpus in parallel and return byte-token-sequence frequencies.
# Input example:  input_path="data.txt", special_tokens=["<|endoftext|>"], num_workers=4
# Output example: Counter({(b" ", b"t", b"h", b"e"): 10, (b"c", b"a", b"t"): 3})
def pretoken_counts_parallel(input_path, special_tokens, num_workers=None):
    # Normalize input path, and choose worker numbers
    input_path = Path(input_path)
    if num_workers is None:
        available_cpus = os.cpu_count() or 1
        num_workers = min(8, available_cpus)
    num_workers = max(1, num_workers)
    file_size = input_path.stat().st_size

    # Use serial processing for small files to avoid process overhead
    if num_workers == 1 or file_size < 1000000:
        total_byte_counts = pretoken_counts_serial_bytes(input_path, special_tokens)
    else:
        # Chunk the file into parts that can be counted independently
        with input_path.open("rb") as f:
            boundaries = find_chunk_boundaries(f, num_workers * 4, b"<|endoftext|>")

    # Build one task for each non-empty byte range.
        tasks = []
        input_path_string = str(input_path)
        special_tokens_tuple = tuple(special_tokens)
        for index in range(len(boundaries) - 1):
            start = boundaries[index]
            end = boundaries[index + 1]
            if start < end:
                task = (input_path_string, start, end, special_tokens_tuple)
                tasks.append(task)

    # Process chunks concurrently and merge results
        total_byte_counts = Counter()
        actual_worker_count = min(num_workers, len(tasks))
        with Pool(processes=actual_worker_count, initializer=initialize_pretokenization_worker) as pool:
            partial_results = pool.imap_unordered(pretokenize_chunk_bytes, tasks, chunksize=1)
            completed_chunks = 0
            for partial_counts in partial_results:
                completed_chunks += 1
                total_byte_counts.update(partial_counts)
                print(f"Pretokenized chunk ", f"{completed_chunks}/{len(tasks)}", flush=True)

    # Convert each unique bytes pre-token into initial byte tokens once
    word_counts = Counter()
    for token_bytes, frequency in total_byte_counts.items():
        byte_token_sequence = []
        for byte_value in token_bytes:
            byte_token = BYTE_TOKENS[byte_value]
            byte_token_sequence.append(byte_token)
        word = tuple(byte_token_sequence)
        word_counts[word] = frequency
    return word_counts

# Pre-tokenize an entire corpus serially into byte-token-sequence frequencies.
# Input example:  text file containing "Hello Hello"
# Output example: {(b"H", b"e", b"l", b"l", b"o"): 2}
def pretoken_counts(input_path, special_tokens):
    text = Path(input_path).read_text(encoding="utf-8")
    word_counts = Counter()
    for ordinary_text in split_special_tokens(text, special_tokens):
        for match in GPT2_PRETOKEN_PATTERN.finditer(ordinary_text):
            pretoken_bytes = match.group(0).encode("utf-8")
            word = tuple(BYTE_TOKENS[byte] for byte in pretoken_bytes)
            word_counts[word] += 1
    return word_counts

# Store one pair-count snapshot with max-heap ordering
@dataclass(frozen=True)
class PairHeapEntry:
    count: int
    pair: tuple[bytes, bytes]
    def __lt__(self, other: "PairHeapEntry"):
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair

# Build a max-heap from the current pair counts
def build_pair_heap(pair_counts):
    pair_heap = []
    for pair, count in pair_counts.items():
        if count <= 0:
            continue
        entry = PairHeapEntry(count, pair)
        pair_heap.append(entry)
    heapq.heapify(pair_heap)
    return pair_heap

# Push the current count of one pair into the lazy heap
def push_pair_to_heap(pair_heap, pair_counts, pair):
    current_count = pair_counts.get(pair, 0)
    if current_count <= 0:
        return
    entry = PairHeapEntry(current_count, pair)
    heapq.heappush(pair_heap, entry)

# Pop stale heap entries until the current best pair is found
def pop_best_pair(pair_heap, pair_counts):
    while pair_heap:
        entry = heapq.heappop(pair_heap)
        current_count = pair_counts.get(entry.pair, 0)
        if current_count > 0 and current_count == entry.count:
            return entry.pair, current_count
    return None, 0

# Train a byte-level BPE vocabulary and ordered list of merge operations.
# Input example:  train_bpe("data.txt", 300, ["<|endoftext|>"])
# Output example: ({0: b"\x00", ..., 256: b"<|endoftext|>", 257: b"th"}, [(b"t", b"h"), ...])
def train_bpe(input_path, vocab_size, special_tokens):
    # Validate the arguments
    if vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if not isinstance(special_tokens, list):
        raise TypeError("special_tokens must be a list of strings")
    if any(not isinstance(token, str) for token in special_tokens):
        raise TypeError("Every special token must be a string")

    unique_special_tokens = list(dict.fromkeys(special_tokens))
    minimum_vocab_size = 256 + len(unique_special_tokens)
    if vocab_size < minimum_vocab_size:
        raise ValueError( f"vocab_size must be at least {minimum_vocab_size}: ", "256 byte tokens plus the special tokens")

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

    # Pre-tokenize the corpus and count pre-token frequencies
    t0 = perf_counter()
    word_counts = pretoken_counts_parallel(input_path, unique_special_tokens, 4)
    t1 = perf_counter()
    print(f"Pretokenization: {t1 - t0:.2f}s", flush=True)

    # Build pair counts and an inverted pair-to-word index
    pair_counts = Counter()
    pair_to_words = defaultdict(set)
    for word, frequency in word_counts.items():
        local_pair_counts = count_pairs(word)
        for pair, occurrences in local_pair_counts.items():
            pair_counts[pair] += frequency * occurrences
            pair_to_words[pair].add(word)
    # Build the heap once after the initial pair statistics are ready
    pair_heap = build_pair_heap(pair_counts)

    t2 = perf_counter()
    print(f"Pair-index initialization: {t2 - t1:.2f}s", flush=True)

    # return merges: list[tuple[bytes, bytes]]
    # A list of BPE merges produced from training. Each list item is a tuple of bytes (<token1>, <token2>),
    # representing that <token1> was merged with <token2>. The merges should be ordered by order of creation.
    merges = []
    merge_count = 0
    target_merges = vocab_size - len(vocab)

    # Repeatedly merge the highest-frequency pair until the vocabulary is full
    while len(vocab) < vocab_size and pair_counts:
        best_pair, best_frequency = pop_best_pair(pair_heap, pair_counts)
        if best_pair is None or best_frequency <= 0: break

        # Add the newly merged token to the vocabulary and merge history
        vocab[next_token_id] = best_pair[0] + best_pair[1]
        next_token_id += 1
        merges.append(best_pair)

        # Find only the words affected by this pair
        affected_words = tuple(pair_to_words.get(best_pair, ()))
        transformed_counts = Counter()
        dirty_pairs = set()

        # remove affected old words and their pair contributions
        for old_word in affected_words:
            frequency = word_counts.pop(old_word, None)
            if frequency is None: continue

            old_local_counts = count_pairs(old_word)
            for pair, occurrences in old_local_counts.items():
                updated_count = pair_counts.get(pair, 0) - frequency * occurrences
                if updated_count <= 0:
                    pair_counts.pop(pair, None)
                else:
                    pair_counts[pair] = updated_count
                dirty_pairs.add(pair)
                words = pair_to_words.get(pair)
                if words is not None:
                    words.discard(old_word)
                    if not words:
                        pair_to_words.pop(pair, None)
            # Apply the selected merge and combine duplicate transformed words.
            new_word = merge_pair(old_word, best_pair)
            transformed_counts[new_word] += frequency

        # Add transformed words and their new pair contributions
        for new_word, frequency in transformed_counts.items():
            word_counts[new_word] += frequency
            new_local_counts = count_pairs(new_word)
            for pair, occurrences in new_local_counts.items():
                # Add the transformed word's weighted contribution.
                pair_counts[pair] = (pair_counts.get(pair, 0) + frequency * occurrences)
                pair_to_words[pair].add(new_word)
                dirty_pairs.add(pair)

        for pair in dirty_pairs:
            count = pair_counts.get(pair, 0)
            if count > 0:
                heapq.heappush(pair_heap, PairHeapEntry(count, pair))
        merge_count += 1

        if merge_count % 100 == 0:
            print(f"Merge {merge_count}/{target_merges},", f"affected words={len(affected_words):,},", f"dirty pairs={len(dirty_pairs):,},", f"active pairs={len(pair_counts):,},", f"heap entries={len(pair_heap):,}", flush=True)
        if merge_count % 25 == 0 and len(pair_heap) > 3 * len(pair_counts):
            pair_heap = build_pair_heap(pair_counts)

    t3 = perf_counter()
    print(f"Merge loop: {t3 - t2:.2f}s", flush=True)
    print(f"Total: {t3 - t0:.2f}s", flush=True)
    return vocab, merges