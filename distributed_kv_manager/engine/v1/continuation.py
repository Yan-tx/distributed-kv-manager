"""Propose token IDs from committed text in ONE row. vLLM verifies every ID.

No per-request history survives a call, including for recycled batch rows.
The proposer never reads KV slots or uncommitted columns in token_ids_cpu.
"""
import numpy as np

PROPOSER = "distributed_kv_manager.engine.v1.continuation.ContextProposer"


def options(count, max_seqs=4):
    if type(max_seqs) is not int or not 1 <= max_seqs <= 32:
        raise ValueError("expected 1 to 32 synchronous rows")
    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError("expected 1 to 16 speculative tokens")
    # vLLM 0.26 pads new, single-token rows joining a running decode batch
    # with K invalid (-1) columns on its static, uniform-graph path. We
    # support ragged verification, so use the standard batch-size schedule
    # with an identical ceiling for every batch size.
    return dict(method="custom_class", model=PROPOSER, num_speculative_tokens=count,
                num_speculative_tokens_per_batch_size=[(1, max(4, max_seqs), count)])


def supported(spec):
    k = getattr(spec, "num_speculative_tokens", None)
    return (getattr(spec, "method", None) == "custom_class"
            and getattr(spec, "model", None) == PROPOSER
            and type(k) is int and 1 <= k <= 16
            and any(getattr(spec, "num_speculative_tokens_per_batch_size", None)
                    in ([(1, n, k)], [[1, n, k]]) for n in range(4, 33))
            and getattr(spec, "synthetic_acceptance_rates", None) is None
            and getattr(spec, "synthetic_acceptance_length", None) is None
            and getattr(spec, "rejection_sample_method", "standard") == "standard")


def propose_row(seq, budget):
    """Use suffix length as a confidence gate. Limit repetitive-token work."""
    n = len(seq)
    if n < 7 or budget < 1:
        return []
    # Consider only earlier occurrences of the last token. An overlapping
    # match allows a short period to extend beyond the last committed token.
    candidates = np.flatnonzero(seq[:-1] == seq[-1])[-96:]
    if not candidates.size:
        return []
    width = 1
    while width < min(n, 24):
        pos = candidates[candidates >= width]
        pos = pos[seq[pos - width] == seq[n - width - 1]]
        if not pos.size:
            break
        candidates = pos
        width += 1
    if width < 6:
        return []
    limit = min(budget, 8 if width < 10 else budget)
    start = int(candidates[-1]) + 1
    period = n - start
    if period < limit:
        if width < period:
            limit = period
        else:
            return (seq[start:n].tolist() * ((limit + period - 1) // period))[:limit]
    return seq[start:start+limit].tolist()


class ContextProposer:
    def __init__(self, vllm_config):
        spec = vllm_config.speculative_config
        if not supported(spec):
            raise ValueError("unsupported draft settings")
        self.limit = vllm_config.model_config.max_model_len
        self.k = spec.num_speculative_tokens

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu,
                slot_mappings=None):
        drafts = []
        for i, accepted in enumerate(sampled_token_ids):
            n = int(num_tokens_no_spec[i])
            if not accepted or not 0 < n < self.limit or n > token_ids_cpu.shape[1]:
                drafts.append([])
                continue
            # For wide, long batches avoid an O(B * context) CPU scan for
            # incidental suffix matches on each token. The scheduler can
            # still use committed-page proposals with target verification.
            if len(sampled_token_ids) >= 4 and n >= 98304:
                drafts.append([])
                continue
            seq = token_ids_cpu[i, :n]
            if len(accepted) > n or seq[-len(accepted):].tolist() != accepted:
                drafts.append([])
                continue
            drafts.append(propose_row(seq, min(self.k, self.limit - n - 1)))
        return drafts


def greedy(req):
    p = req.sampling_params
    return not (p is None or p.temperature != 0 or p.min_p or p.logit_bias
            or p.prompt_logprobs is not None or p.logprobs is not None
            or p.frequency_penalty or p.presence_penalty or p.repetition_penalty != 1
            or p.bad_words or p.allowed_token_ids is not None
            or p.structured_outputs is not None)


def remaining(req):
    if not greedy(req):
        return []
    limit = max(0, req.max_tokens - req.num_output_tokens - 1)
    return req.spec_token_ids[:limit]


def gate_batch(requests):
    """Avoid a larger forward and rejection sampler for a lone weak match.

    Clear proposals when less than half the live batch has a candidate.
    All other rows still take a normal target-model step.
    """
    proposed = [(req, remaining(req)) for req in requests if req.spec_token_ids]
    enabled = sum(bool(ids) for _, ids in proposed) * 2 >= len(requests)
    for req, ids in proposed:
        req.spec_token_ids = ids if enabled else []


def preserve_four(requests, page_proposals, *, short=False):
    """Decline asymmetric suffix speculation while all four rows are aligned.

    Previously observed page continuations are checked independently by the
    usual greedy verifier. A mixed-length or unrelated cohort is unchanged.
    """
    if len(requests)!=4 or page_proposals:
        return False
    r=requests[0]
    n=r.num_prompt_tokens
    if (short and all(x.num_prompt_tokens <= 2048 and x.max_tokens == r.max_tokens
                      and x.num_output_tokens == r.num_output_tokens for x in requests)):
        # A partial proposal forces an eager verification then fragments
        # an aligned short decode into new graph widths. Leave unanimous
        # proposals and any committed page hints alone.
        if any(x.spec_token_ids for x in requests) and not all(x.spec_token_ids for x in requests):
            for x in requests:
                x.spec_token_ids = []
            return True
        return False
    if n<98304 or len(r.block_hashes)<6144:
        return False
    point=n//16-64
    if any(x.num_output_tokens!=r.num_output_tokens
           or x.max_tokens!=r.max_tokens or abs(x.num_prompt_tokens-n)>256
           or len(x.block_hashes)<=point or x.block_hashes[point]!=r.block_hashes[point]
           for x in requests):
        return False
    if not any(x.spec_token_ids for x in requests) or all(x.spec_token_ids for x in requests):
        return False
    for x in requests:
        x.spec_token_ids=[]
    return True
