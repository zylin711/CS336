import math
import torch
from torch import nn

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        # Store W (not W^T) for memory ordering reasons, putting it in an nn.Parameter. shape: (d_out, d_in)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        # Init: N(0, 2/ (d_in+d_out)), truncated to [-3σ,3σ]
        sigma = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3*sigma, b=3*sigma)

    # Apply the linear transformation to the input.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y_o = sum(x_i, w_oi)
        return torch.einsum("...i,oi->...o", x, self.weight)

class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.weight = nn.Parameter(torch.empty(num_embeddings,embedding_dim, device=device, dtype=dtype))
        # Init: N(0, 1), truncated to[-3, 3]
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3, b=3)

    # Lookup the embedding vectors for the given token IDs.
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((d_model,), device=device, dtype=dtype))

    # Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x = x / rms
        y = x * self.weight
        return y.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if d_ff is None:
            d_ff = int(math.ceil(8.0 * d_model / 3.0))
        # Position-Wise Feed-Forward FFN(x) = SwiGLU(x, w1, w2, w3) = w2((w1x * torch.sigmoid(w1x)) * w3(x))
        # w1: (d_ff, d_model), w2: (d_ff, d_model), w3: (d_model, d_ff)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.w1 = Linear(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)
        self.w2 = Linear(in_features=d_ff, out_features=d_model, device=device, dtype=dtype)
        self.w3 = Linear(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w1(x)
        value = self.w3(x)
        silu_gate = gate * torch.sigmoid(gate)
        return self.w2(silu_gate * value)

# Rotary Positional Embedding
class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None) -> None:
        super().__init__()
        self.theta = float(theta)
        self.d_k = int(d_k)
        self.max_seq_len = int(max_seq_len)

        # k = 0, 1, ..., d_k / 2 - 1, inverse frequencies = theta^(-2k / d_k)
        inverse_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k))
        # positions: [0, 1, ..., max_seq_len]
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        # angles: (max_seq_len, d_k / 2)
        angles = torch.einsum("i,j->ij", positions, inverse_freq)

        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    # Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # Look up the angles for each token position.
        # Shape: (..., seq_len, d_k / 2)
        cos = self.cos[token_positions].to(dtype=x.dtype)
        sin = self.sin[token_positions].to(dtype=x.dtype)

        # Pair adjacent elements
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos
        # Interleave even/odd back to (..., seq_len, d_k)
        rotated = torch.stack([rotated_even, rotated_odd], dim=-1)
        return rotated.flatten(start_dim=-2)

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_value = torch.max(x, dim, keepdim=True).values
    shifted = x - max_value
    exp_x = torch.exp(shifted)
    return exp_x / torch.sum(exp_x, dim, keepdim=True)

def scaled_dot_product_attention(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    # queries: (..., q_len, d_k), keys: (..., k_len, d_k), values: (..., k_len, d_v)
    d_k = queries.shape[-1]
    # scores_qk = (..., q_len, d_k) × (..., k_len, d_k) -> (..., q_len, k_len)
    scores = torch.einsum("...qd,...kd->...qk", queries, keys)
    scores = scores / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attention_weights = softmax(scores, dim=-1)
    # output = attention_weights × values = (..., q_len, k_len) × (..., k_len, d_v) -> (..., q_len, d_v)
    output = torch.einsum("...qk,...kv->...qv", attention_weights, values)
    return output

class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float | None = None, max_seq_len: int | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        if theta is not None:
            self.rope = RoPE(theta=theta, d_k=self.head_dim, max_seq_len=max_seq_len, device=device)
        else:
            self.rope = None

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # x: (..., seq_len, d_model)
        seq_len = x.shape[-2]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # (..., seq_len, d_model) -> (..., seq_len, num_heads, head_dim)
        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_heads, self.head_dim))

        # (..., seq_len, num_heads, head_dim) -> (..., num_heads, seq_len, head_dim)
        q = q.transpose(-3, -2)
        k = k.transpose(-3, -2)
        v = v.transpose(-3, -2)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        # (..., num_heads, seq_len, head_dim) -> (..., num_heads, seq_len, head_dim)
        attended = scaled_dot_product_attention(q, k, v, mask=causal_mask)
        # (..., num_heads, seq_len, head_dim) -> (..., seq_len, num_heads, head_dim)
        attended = attended.transpose(-3, -2)
        # (..., seq_len, num_heads, head_dim) -> (..., seq_len, d_model)
        attended = attended.flatten(-2)
        return self.output_proj(attended)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)

        self.ln1 = RMSNorm(d_model, eps, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, theta, max_seq_len, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, eps, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, theta: float, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)

        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, theta, max_seq_len=context_length, eps=eps, device=device, dtype=dtype) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model, eps, device=device, dtype=dtype)
        self.lm_head = Linear(in_features=d_model, out_features=vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = token_ids.shape[-1]
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=token_ids.device)
        # (..., seq_len) -> (..., seq_len, d_model)
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x, token_positions=token_positions)
        # (..., seq_len, d_model)
        x = self.ln_final(x)
        # (..., seq_len, d_model) -> (..., seq_len, vocab_size)
        logits = self.lm_head(x)
        return logits