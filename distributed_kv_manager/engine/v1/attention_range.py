"""Protect BF16 FlashInfer 0.6.14 FA2 plans from the finite -5e4 mask.

Raw QK scores in Qwen2.5's last layer can be below the internal sentinel.
Move an exact power of two from Q into the plan's softmax scale. Thus
softmax, the common and private LSE units and all persistent KV bytes stay
unchanged. The worker only uses these helpers for unquantized BF16 inputs.
"""
DIVISOR = 256.0


def fi_scale(scale):
    return scale * DIVISOR


def fi_query(q):
    # Do not modify the projection or any other view of the fused QKV.
    return q * (1.0 / DIVISOR)
