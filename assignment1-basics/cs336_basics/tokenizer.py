import pickle
import regex

# Store the GPT-2 pre-tokenization pattern, each worker can compile its own refex instance.
GPT2_PRETOKEN_PATTERN_STRING = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
GPT2_PRETOKEN_PATTERN = regex.compile(GPT2_PRETOKEN_PATTERN_STRING)

class Tokenizer:
    # Construct a tokenizer from a given vocabulary, list of merges, and a list of special tokens.
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        if special_tokens is None:
            special_tokens = []

        # Remove duplicate special tokens
        self.special_tokens = list(dict.fromkeys(special_tokens))
        # Reverse vocabulary: token bytes -> token ID.
        self.token_to_id = {}
        for token_id, token_bytes in self.vocab.items():
            self.token_to_id[token_bytes] = token_id
        # Add user-provided special tokens that are not already in the vocab
        next_token_id = (max(self.vocab.keys(), default=-1) + 1)

        for special_token in self.special_tokens:
            special_bytes = special_token.encode("utf-8")
            if special_bytes in self.token_to_id:
                continue
            self.vocab[next_token_id] = special_bytes
            self.token_to_id[special_bytes] = next_token_id
            next_token_id += 1

        # Store each merge's creation order
        self.merge_ranks = {}
        for rank, pair in enumerate(self.merges):
            self.merge_ranks[pair] = rank
        # Compile a regex that preserves special tokens while splitting text
        self.special_token_pattern = self.build_special_token_pattern()

    # Constructs and return a Tokenizer from a serialized vocabulary and list of merges
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    # Build a regex that matches any configured special token
    def build_special_token_pattern(self,):
        if not self.special_tokens:
            return None
        # Match longer special tokens first in case tokens overlap
        ordered_tokens = sorted(self.special_tokens, key=len, reverse=True)
        escaped_tokens = []
        for token in ordered_tokens:
            escaped = regex.escape(token)
            escaped_tokens.append(escaped)
        # Capturing parentheses make regex.split preserve matched tokens
        pattern_string = ("(" + "|".join(escaped_tokens) + ")")
        return regex.compile(pattern_string)

    # Yield text pieces together with whether each piece is special
    def split_on_special_tokens(self, text):
        if self.special_token_pattern is None:
            if text:
                yield text, False
            return
        parts = self.special_token_pattern.split(text)
        special_token_set = set(self.special_tokens)
        for part in parts:
            if not part:
                continue
            is_special = part in special_token_set
            yield part, is_special

    # Merge every non-overlapping occurrence of one pair
    @staticmethod
    def merge_pair(tokens, pair):
        left, right = pair
        merged_token = left + right
        result = []
        index = 0

        while index < len(tokens):
            if index + 1 < len(tokens) and tokens[index] == left and tokens[index + 1] == right:
                result.append(merged_token)
                index += 2
            else:
                result.append(tokens[index])
                index += 1
        return tuple(result)

    # Apply learned BPE merges to one UTF-8 pre-token
    def apply_bpe(self, pretoken_bytes):
        token_list = []
        for byte_value in pretoken_bytes:
            token = bytes((byte_value,))
            token_list.append(token)
        tokens = tuple(token_list)

        if len(tokens) < 2:
            return tokens
        while len(tokens) >= 2:
            # Find all currently adjacent pairs
            adjacent_pairs = set(zip(tokens, tokens[1:]))
            # Keep only pairs that appeared during BPE training
            applicable_pairs = []
            for pair in adjacent_pairs:
                if pair in self.merge_ranks:
                    applicable_pairs.append(pair)
            if not applicable_pairs: break

            # Apply the merge learned earliest during training.
            best_pair = min(applicable_pairs, key=self.merge_ranks.__getitem__,)
            tokens = self.merge_pair(tokens, best_pair)
        return tokens

    # Pre-tokenize ordinary text and yield its BPE token IDs
    def encode_ordinary_text(self, text):
        for match in GPT2_PRETOKEN_PATTERN.finditer(text):
            pretoken_text = match.group(0)
            pretoken_bytes = pretoken_text.encode("utf-8")
            bpe_tokens = self.apply_bpe(pretoken_bytes)
            for token_bytes in bpe_tokens:
                token_id = self.token_to_id.get(token_bytes)
                if token_id is None:
                    raise ValueError(f"A token is not "f"in the vocabulary: {token_bytes!r}")
                yield token_id

    # Encode an input string into a list of token IDs
    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        # Handle special tokens before ordinary pre-tokenization.
        for piece, is_special in self.split_on_special_tokens(text):
            if is_special:
                special_bytes = piece.encode("utf-8")
                token_ids.append(self.token_to_id[special_bytes])
            else:
                token_ids.extend(self.encode_ordinary_text(piece))
        return token_ids

    # Lazily encode strings from an iterable and yield token IDs
    def encode_iterable(self, iterable):
        for text_chunk in iterable:
            if not isinstance(text_chunk, str):
                raise TypeError("Every iterable element must be a string")
            yield from self.encode(text_chunk)

    # Decode token IDs into text, replacing invalid UTF-8 bytes
    def decode(self, ids):
        token_byte_sequences: list[bytes] = []
        for token_id in ids:
            if token_id not in self.vocab:
                raise ValueError(f"Unknown token ID: {token_id}")
            token_byte_sequences.append(self.vocab[token_id])
        combined_bytes = b"".join(token_byte_sequences)
        return combined_bytes.decode("utf-8", errors="replace")