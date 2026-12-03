#!/usr/bin/env python3
"""Dummy-model and independent NumPy reference-oracle tests for DSpark, DSpine, and DFlash2.

Note: Real drafter checkpoints for qwen35exp/qwen4exp are not yet available, so
this test validates GGUF loading, graph execution, KV management, rollback, CLI
integration, and numerical parity against independent NumPy implementations on
synthetic dummy target and drafter GGUFs.
"""
import argparse
import json
import math
import os
import struct
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

from reference import Reference, sigmoid, silu, softmax
from qwen35_reference import Qwen35Reference
from test_reference import run
from test_qwen35 import fixture as qwen35_fixture, write_gguf as write_f32_gguf


def quantize_q8_0(arr):
    """Quantize a float32 tensor with last dim divisible by 32 into ggml Q8_0 bytes."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    assert a.shape[-1] % 32 == 0, f"Q8_0 requires inner dim % 32 == 0, got {a.shape}"
    blocks = a.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float16)
    fscales = scales.astype(np.float32)
    inv = np.divide(1.0, fscales, out=np.zeros_like(fscales), where=fscales != 0)
    q = np.clip(np.rint(blocks * inv[:, None]), -128, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    dequant = (fscales[:, None] * q.astype(np.float32)).reshape(a.shape)
    return out.tobytes(), dequant


def write_drafter_gguf(path, metadata, tensors, q8_names=()):
    """Write a GGUF v3 file supporting F32, I64, and Q8_0 tensors.

    `tensors` maps tensor name -> numpy ndarray in PyTorch/NumPy layout
    (reversed relative to ggml ne[0..n-1]). Returns a dict of dequantized F32
    (or I64) arrays for the NumPy reference oracle.
    """
    q8_set = set(q8_names)
    def pack_str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_val(kind, v):
        if kind == 8:
            return pack_str(v)
        if kind == 9:
            elem_kind, items = v
            return struct.pack("<IQ", elem_kind, len(items)) + b"".join(pack_val(elem_kind, x) for x in items)
        return struct.pack({4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q"}[kind], v)

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for k, (kind, val) in metadata.items():
        header += pack_str(k) + struct.pack("<I", kind) + pack_val(kind, val)

    blobs = []
    oracle = {}
    offset = 0
    for name, arr in tensors.items():
        ggml_shape = tuple(reversed(arr.shape))
        if arr.dtype == np.int64:
            ggml_type = 27  # GGML_TYPE_I64
            raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
            oracle[name] = arr.astype(np.int64).copy()
        elif name in q8_set:
            ggml_type = 8   # GGML_TYPE_Q8_0
            raw, deq = quantize_q8_0(arr)
            oracle[name] = deq
        else:
            ggml_type = 0   # GGML_TYPE_F32
            f32 = np.ascontiguousarray(arr, dtype="<f4")
            raw = f32.tobytes()
            oracle[name] = f32.astype(np.float32).copy()
        header += pack_str(name) + struct.pack("<I", len(ggml_shape))
        header += struct.pack("<" + "Q" * len(ggml_shape), *ggml_shape)
        header += struct.pack("<IQ", ggml_type, offset)
        blobs.append(raw)
        offset += (len(raw) + 31) // 32 * 32

    with path.open("wb") as f:
        f.write(header + b"\0" * (-len(header) % 32))
        for raw in blobs:
            f.write(raw)
            f.write(b"\0" * (-len(raw) % 32))
    return oracle


def rms_norm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)) * w


def rope_neox(x, positions, rope_base):
    """Apply NeoX RoPE to x[..., D] with positions shape [T]."""
    d = x.shape[-1]
    pos = np.asarray(positions, dtype=np.float32)[:, None, None]  # [T, 1, 1]
    inv_freq = np.float32(1.0) / (np.float32(rope_base) ** (np.arange(d // 2, dtype=np.float32) * 2.0 / d))
    theta = pos * inv_freq[None, None, :]
    out = x.copy()
    a, b = x[..., :d // 2], x[..., d // 2:]
    out[..., :d // 2] = a * np.cos(theta) - b * np.sin(theta)
    out[..., d // 2:] = a * np.sin(theta) + b * np.cos(theta)
    return out


def top_k_indices(scores, k):
    """Return top-k indices sorted descending by score (matching deterministic tie-break)."""
    return np.argsort(-scores, kind="stable")[:k]


def build_base_drafter(rng, target_cfg, *, arch="dflash", layers=2, block_size=8,
                       target_layers=(0, 3), q_heads=4, kv_heads=2, head_dim=16, ffn=128,
                       sliding_window=0, mask_token_id=1, include_embd=False, include_output=False,
                       draft_vocab=None):
    H = target_cfg["hidden"]
    V = target_cfg["vocab"]
    Vd = V if draft_vocab is None else draft_vocab
    p = arch + "."
    meta = {
        "general.architecture": (8, arch),
        p + "block_count": (4, layers),
        p + "embedding_length": (4, H),
        p + "feed_forward_length": (4, ffn),
        p + "attention.head_count": (4, q_heads),
        p + "attention.head_count_kv": (4, kv_heads),
        p + "attention.key_length": (4, head_dim),
        p + "attention.layer_norm_rms_epsilon": (6, 1e-6),
        p + "rope.freq_base": (6, float(target_cfg["rope_base"])),
        p + "attention.sliding_window": (4, sliding_window),
        p + "block_size": (4, block_size),
        p + "vocab_size": (4, V),
        p + "target_layers": (9, (5, list(target_layers))),
        p + "mask_token_id": (4, mask_token_id),
    }

    def mat(shape, scale=None):
        s = math.sqrt(2.0 / shape[-1]) if scale is None else scale
        return (rng.uniform(-1.0, 1.0, shape) * s).astype(np.float32)

    def norm_w(dim):
        return (1.0 + 0.05 * rng.uniform(-1.0, 1.0, (dim,))).astype(np.float32)

    t = {
        "fc.weight": mat((H, len(target_layers) * H)),
        "enc.output_norm.weight": norm_w(H),
        "output_norm.weight": norm_w(H),
    }
    if include_embd:
        t["token_embd.weight"] = mat((V, H), 0.15)
    if include_output or Vd != V:
        t["output.weight"] = mat((Vd, H), 0.25)

    for l in range(layers):
        bp = f"blk.{l}."
        t[bp + "attn_norm.weight"] = norm_w(H)
        t[bp + "attn_q.weight"] = mat((q_heads * head_dim, H))
        t[bp + "attn_k.weight"] = mat((kv_heads * head_dim, H))
        t[bp + "attn_v.weight"] = mat((kv_heads * head_dim, H))
        t[bp + "attn_output.weight"] = mat((H, q_heads * head_dim))
        t[bp + "attn_q_norm.weight"] = norm_w(head_dim)
        t[bp + "attn_k_norm.weight"] = norm_w(head_dim)
        t[bp + "ffn_norm.weight"] = norm_w(H)
        t[bp + "ffn_gate.weight"] = mat((ffn, H))
        t[bp + "ffn_up.weight"] = mat((ffn, H))
        t[bp + "ffn_down.weight"] = mat((H, ffn))
    return meta, t


def make_dspark(rng, target_cfg, *, markov="vanilla", sample_from_anchor=True,
                with_mask_embd=False, with_conf=False, with_d2t=False, with_bias=True,
                sliding_window=0, rank=32, layers=2, block_size=8, target_layers=(0, 3)):
    H, V = target_cfg["hidden"], target_cfg["vocab"]
    Vd = 64 if with_d2t else V
    meta, t = build_base_drafter(
        rng, target_cfg, arch="dflash", layers=layers, block_size=block_size,
        target_layers=target_layers, sliding_window=sliding_window,
        include_output=with_d2t, draft_vocab=Vd,
    )
    meta["dflash.sample_from_anchor"] = (7, bool(sample_from_anchor))
    meta["dflash.markov_head_type"] = (8, markov)

    def mat(shape, scale=0.35):
        return (rng.uniform(-1.0, 1.0, shape) * scale).astype(np.float32)

    t["markov_w1.weight"] = mat((V, rank), 0.35)
    t["markov_w2.weight"] = mat((Vd, rank), 0.35)
    if with_bias:
        t["markov_w2.bias"] = mat((Vd,), 0.2)
    if markov == "gated":
        t["markov_gate_proj.weight"] = mat((rank, H + rank), 0.25)
        t["markov_gate_proj.bias"] = mat((rank,), 0.1)
    elif markov == "rnn":
        t["joint_proj.weight"] = mat((3 * rank, 2 * rank + H), 0.2)
        t["joint_proj.bias"] = mat((3 * rank,), 0.1)
    if with_conf:
        t["conf_proj.weight"] = mat((1, H + rank), 0.25)
        t["conf_proj.bias"] = np.array([0.15], dtype=np.float32)
    if with_mask_embd:
        t["mask_embd.weight"] = mat((block_size - 1, H), 0.15)
    if with_d2t:
        # Spread deterministic unique target token ids covering prompt/generated range.
        d2t = np.linspace(0, V - 1, Vd, dtype=np.int64)
        t["d2t"] = d2t
    return meta, t


def make_dflash2(rng, target_cfg, *, layers=2, block_size=8, target_layers=(0, 3),
                 kernel_size=2, group_size=4, selector_rank=16, top_k=8, sliding_window=0):
    H, V = target_cfg["hidden"], target_cfg["vocab"]
    meta, t = build_base_drafter(
        rng, target_cfg, arch="dflash", layers=layers, block_size=block_size,
        target_layers=target_layers, sliding_window=sliding_window,
    )
    meta["dflash.conv_kernel_size"] = (4, kernel_size)
    meta["dflash.conv_group_size"] = (4, group_size)
    meta["dflash.selector_rank"] = (4, selector_rank)
    meta["dflash.selector_top_k"] = (4, top_k)

    def mat(shape, scale=0.25):
        return (rng.uniform(-1.0, 1.0, shape) * scale).astype(np.float32)

    t["selector_predecessor.weight"] = mat((V, selector_rank), 0.3)
    t["selector_successor.weight"] = mat((V, selector_rank), 0.3)
    t["selector_hidden.weight"] = mat((selector_rank, H), 0.25)
    projected = 2 * kernel_size * (H // group_size)
    for l in range(layers):
        bp = f"blk.{l}."
        # ggml shape [H, K, 2] -> NumPy shape [2, K, H]
        t[bp + "attn_conv_base"] = mat((2, kernel_size, H), 0.2)
        t[bp + "attn_conv_proj.weight"] = mat((projected, H), 0.15)
        t[bp + "ffn_conv_base"] = mat((2, kernel_size, H), 0.2)
        t[bp + "ffn_conv_proj.weight"] = mat((projected, H), 0.15)
    return meta, t


def make_dspine(rng, target_cfg, *, layers=2, block_size=8, target_layers=(0, 3),
                code_size=32, rank=16, head_topk=8, sliding_window=0):
    H, V = target_cfg["hidden"], target_cfg["vocab"]
    meta, t = build_base_drafter(
        rng, target_cfg, arch="dspine", layers=layers, block_size=block_size,
        target_layers=target_layers, sliding_window=sliding_window,
    )
    meta["dspine.draft_block_causal"] = (7, True)
    meta["dspine.bridge_code_size"] = (4, code_size)
    meta["dspine.bridge_rank"] = (4, rank)
    meta["dspine.bridge_eps"] = (6, 1e-6)
    meta["dspine.head_topk"] = (4, head_topk)

    def mat(shape, scale=0.25):
        return (rng.uniform(-1.0, 1.0, shape) * scale).astype(np.float32)

    t["bridge.prev.weight"] = mat((rank, code_size), 0.25)
    t["bridge.gate.weight"] = mat((rank, code_size), 0.25)
    t["bridge.gate.bias"] = mat((rank,), 0.1)
    t["bridge.predecessor_gate.weight"] = mat((rank, code_size), 0.25)
    t["bridge.read.weight"] = mat((code_size, H), 0.25)
    if layers > 1:
        # ggml shape [H, C, L-1] -> NumPy shape [L-1, C, H]
        t["bridge.early_read.weight"] = mat((layers - 1, code_size, H), 0.25)
    # ggml shape [R, H, L] -> NumPy shape [L, H, R]
    t["bridge.feature_write.weight"] = mat((layers, H, rank), 0.25)
    t["bridge.codebook"] = mat((V, code_size), 0.25)
    return meta, t


class DrafterOracle:
    """Independent NumPy reference for DSpark, DFlash2, and DSpine."""

    def __init__(self, meta, weights, target_embd, target_head, variant):
        self.meta = {k: v[1] for k, v in meta.items()}
        self.w = weights
        self.target_embd = target_embd
        self.target_head = target_head
        self.variant = variant
        self.arch = self.meta["general.architecture"]
        p = self.arch + "."
        self.layers = self.meta[p + "block_count"]
        self.H = self.meta[p + "embedding_length"]
        self.q_heads = self.meta[p + "attention.head_count"]
        self.kv_heads = self.meta[p + "attention.head_count_kv"]
        self.head_dim = self.meta[p + "attention.key_length"]
        self.eps = self.meta[p + "attention.layer_norm_rms_epsilon"]
        self.rope_base = self.meta[p + "rope.freq_base"]
        self.sliding_window = self.meta[p + "attention.sliding_window"]
        self.block_size = self.meta[p + "block_size"]
        self.vocab = self.meta[p + "vocab_size"]
        self.target_layers = self.meta[p + "target_layers"][1]
        self.mask_token_id = self.meta[p + "mask_token_id"]
        self.tok_embd = self.w.get("token_embd.weight", self.target_embd)
        self.lm_head = self.w.get("output.weight", self.target_head)

    def encode_context(self, layer_hiddens):
        """layer_hiddens: list of [L_target][H] per context position t=0..T-1."""
        T = len(layer_hiddens)
        feats = np.stack([
            np.concatenate([layer_hiddens[t][lid] for lid in self.target_layers], axis=0)
            for t in range(T)
        ], axis=0)  # [T, K*H]
        ctx_h = rms_norm(feats @ self.w["fc.weight"].T, self.w["enc.output_norm.weight"], self.eps)
        pos = np.arange(T, dtype=np.int32)
        kv = []
        for l in range(self.layers):
            bp = f"blk.{l}."
            k = (ctx_h @ self.w[bp + "attn_k.weight"].T).reshape(T, self.kv_heads, self.head_dim)
            k = rope_neox(rms_norm(k, self.w[bp + "attn_k_norm.weight"], self.eps), pos, self.rope_base)
            v = (ctx_h @ self.w[bp + "attn_v.weight"].T).reshape(T, self.kv_heads, self.head_dim)
            kv.append((k, v))
        return kv

    def attention(self, l, xn, ctx_k, ctx_v, synced, causal_block):
        bp = f"blk.{l}."
        B = xn.shape[0]
        pos = np.arange(synced, synced + B, dtype=np.int32)
        q = (xn @ self.w[bp + "attn_q.weight"].T).reshape(B, self.q_heads, self.head_dim)
        q = rope_neox(rms_norm(q, self.w[bp + "attn_q_norm.weight"], self.eps), pos, self.rope_base)
        k_blk = (xn @ self.w[bp + "attn_k.weight"].T).reshape(B, self.kv_heads, self.head_dim)
        k_blk = rope_neox(rms_norm(k_blk, self.w[bp + "attn_k_norm.weight"], self.eps), pos, self.rope_base)
        v_blk = (xn @ self.w[bp + "attn_v.weight"].T).reshape(B, self.kv_heads, self.head_dim)

        k_all = np.concatenate([ctx_k, k_blk], axis=0)  # [synced+B, kv_heads, D]
        v_all = np.concatenate([ctx_v, v_blk], axis=0)
        rep = self.q_heads // self.kv_heads
        k_rep = np.repeat(k_all, rep, axis=1)
        v_rep = np.repeat(v_all, rep, axis=1)
        scores = np.einsum("bhd,thd->bht", q, k_rep) / math.sqrt(float(self.head_dim))

        total = synced + B
        mask = np.zeros((B, total), dtype=np.float32)
        for qi in range(B):
            q_pos = synced + qi
            for ki in range(total):
                if self.sliding_window > 0 and ki < q_pos - self.sliding_window + 1:
                    mask[qi, ki] = -np.inf
                elif causal_block and ki > q_pos:
                    mask[qi, ki] = -np.inf
        probs = softmax(scores + mask[:, None, :])
        out = np.einsum("bht,thd->bhd", probs, v_rep).reshape(B, self.q_heads * self.head_dim)
        return out @ self.w[bp + "attn_output.weight"].T

    def ffn(self, l, h):
        bp = f"blk.{l}."
        fn = rms_norm(h, self.w[bp + "ffn_norm.weight"], self.eps)
        return (silu(fn @ self.w[bp + "ffn_gate.weight"].T) * (fn @ self.w[bp + "ffn_up.weight"].T)) @ self.w[bp + "ffn_down.weight"].T

    def draft(self, layer_hiddens, anchor, count, conf_threshold=0.0):
        kv = self.encode_context(layer_hiddens)
        synced = len(layer_hiddens)
        if self.variant == "dspark":
            return self._draft_dspark(kv, synced, anchor, count, conf_threshold)
        if self.variant == "dflash2":
            return self._draft_dflash2(kv, synced, anchor, count)
        if self.variant == "dspine":
            return self._draft_dspine(kv, synced, anchor, count)
        raise ValueError(self.variant)

    def _draft_dspark(self, kv, synced, anchor, count, conf_threshold):
        sample_from_anchor = self.meta.get("dflash.sample_from_anchor", True)
        draft_beg = 0 if sample_from_anchor else 1
        n_drafts = min(count, self.block_size - 1)
        B = n_drafts + draft_beg
        h = np.empty((B, self.H), dtype=np.float32)
        h[0] = self.tok_embd[anchor]
        if B > 1:
            if "mask_embd.weight" in self.w:
                h[1:] = self.w["mask_embd.weight"][:B - 1]
            else:
                h[1:] = self.tok_embd[self.mask_token_id]

        for l in range(self.layers):
            xn = rms_norm(h, self.w[f"blk.{l}.attn_norm.weight"], self.eps)
            h = h + self.attention(l, xn, kv[l][0], kv[l][1], synced, causal_block=False)
            h = h + self.ffn(l, h)

        embd = rms_norm(h, self.w["output_norm.weight"], self.eps)
        base = embd @ self.lm_head.T  # [B, Vd]
        d2t = self.w.get("d2t")
        if d2t is not None:
            full = np.full((B, self.vocab), -np.inf, dtype=np.float32)
            full[:, d2t] = base
            base = full

        mtype = self.meta.get("dflash.markov_head_type", "vanilla")
        w1 = self.w["markov_w1.weight"]
        w2 = self.w["markov_w2.weight"]
        w2_b = self.w.get("markov_w2.bias")
        prev = anchor
        rnn_state = np.zeros(w1.shape[1], dtype=np.float32)
        drafts = []
        confs = []
        for i in range(draft_beg, B):
            w1_prev = w1[prev]
            if mtype == "gated":
                gin = np.concatenate([embd[i], w1_prev])
                glin = self.w["markov_gate_proj.weight"] @ gin
                if "markov_gate_proj.bias" in self.w:
                    glin = glin + self.w["markov_gate_proj.bias"]
                markov = sigmoid(glin) * w1_prev
            elif mtype == "rnn":
                z = np.concatenate([rnn_state, w1_prev, embd[i]])
                proj = self.w["joint_proj.weight"] @ z + self.w["joint_proj.bias"]
                r = w1.shape[1]
                gate = sigmoid(proj[:r])
                cand = np.tanh(proj[r:2 * r])
                rnn_state = gate * rnn_state + (1.0 - gate) * cand
                markov = np.tanh(proj[2 * r:3 * r])
            else:
                markov = w1_prev
            bias = w2 @ markov
            if w2_b is not None:
                bias = bias + w2_b
            if d2t is not None:
                full_b = np.zeros(self.vocab, dtype=np.float32)
                full_b[d2t] = bias
                bias = full_b
            logits = base[i] + bias
            tok = int(np.argmax(logits))
            drafts.append(tok)
            if "conf_proj.weight" in self.w:
                feat = np.concatenate([embd[i], markov])
                cval = float((self.w["conf_proj.weight"] @ feat)[0])
                if "conf_proj.bias" in self.w:
                    cval += float(self.w["conf_proj.bias"][0])
                confs.append(float(sigmoid(np.float32(cval))))
            prev = tok

        if conf_threshold > 0.0 and confs:
            keep = 0
            while keep < len(drafts) and confs[keep] >= conf_threshold:
                keep += 1
            drafts = drafts[:keep]
        return drafts

    def _dflash2_conv(self, h, dyn, base, side, K, group_size):
        # h: [B, H], dyn: [B, 2*K*G], base: [2, K, H]
        B, H = h.shape
        G = H // group_size
        # ggml reshape [G, K, 2, B] -> NumPy [B, 2, K, G]
        coeffs = dyn.reshape(B, 2, K, G)[:, side, :, :]  # [B, K, G]
        coeffs = np.repeat(coeffs, group_size, axis=2)    # [B, K, H]
        # Note: in ggml_repeat_4d([group_size, G, K, B]), element (e, g) maps to h_idx = g * group_size + e
        # Wait: let's verify! In src/drafter.cpp:
        #   ggml_reshape_4d(coeffs, 1, G, K, B) -> ggml_repeat_4d(group_size, G, K, B) -> reshape_3d(H, K, B)
        # In ggml row-major ne[0]=group_size, ne[1]=G, so index = e + g * group_size -> each group g spans contiguous group_size channels!
        # np.repeat([B, K, G], group_size, axis=2) ALSO repeats each g contiguously group_size times! Exact match!
        w = coeffs + base[side][None, :, :]  # [B, K, H]
        out = np.zeros_like(h)
        for k in range(K):
            if k == 0:
                shifted = h
            else:
                shifted = np.zeros_like(h)
                shifted[k:] = h[:-k]
            out += w[:, k, :] * shifted
        return out

    def _draft_dflash2(self, kv, synced, anchor, count):
        K = self.meta["dflash.conv_kernel_size"]
        group_size = self.meta["dflash.conv_group_size"]
        top_k = self.meta["dflash.selector_top_k"]
        n_drafts = min(count, self.block_size - 1)
        B = n_drafts + 1
        h = np.empty((B, self.H), dtype=np.float32)
        h[0] = self.tok_embd[anchor]
        h[1:] = self.tok_embd[self.mask_token_id]

        for l in range(self.layers):
            bp = f"blk.{l}."
            xn = rms_norm(h, self.w[bp + "attn_norm.weight"], self.eps)
            attn_dyn = xn @ self.w[bp + "attn_conv_proj.weight"].T
            attn_in = self._dflash2_conv(xn, attn_dyn, self.w[bp + "attn_conv_base"], 0, K, group_size)
            attn_out = self.attention(l, attn_in, kv[l][0], kv[l][1], synced, causal_block=False)
            attn_out = self._dflash2_conv(attn_out, attn_dyn, self.w[bp + "attn_conv_base"], 1, K, group_size)
            h = h + attn_out

            fn = rms_norm(h, self.w[bp + "ffn_norm.weight"], self.eps)
            ffn_dyn = fn @ self.w[bp + "ffn_conv_proj.weight"].T
            ffn_in = self._dflash2_conv(fn, ffn_dyn, self.w[bp + "ffn_conv_base"], 0, K, group_size)
            ffn_out = (silu(ffn_in @ self.w[bp + "ffn_gate.weight"].T) *
                       (ffn_in @ self.w[bp + "ffn_up.weight"].T)) @ self.w[bp + "ffn_down.weight"].T
            ffn_out = self._dflash2_conv(ffn_out, ffn_dyn, self.w[bp + "ffn_conv_base"], 1, K, group_size)
            h = h + ffn_out

        embd = rms_norm(h, self.w["output_norm.weight"], self.eps)
        embd_prop = embd[1:]  # positions 1..B-1 predict drafts 0..n_drafts-1 (matches dflash2.cpp)
        logits = embd_prop @ self.lm_head.T  # [n_drafts, V]
        cands = [top_k_indices(logits[p], top_k) for p in range(n_drafts)]
        sel_pred = self.w["selector_predecessor.weight"]
        sel_succ = self.w["selector_successor.weight"]
        sel_hid = self.w["selector_hidden.weight"]

        drafts = []
        pred_tok = anchor
        for p in range(n_drafts):
            cand_p = cands[p]
            u_h = sel_hid @ embd_prop[p]  # [R]
            u_p = sel_pred[pred_tok]      # [R]
            succ = sel_succ[cand_p]       # [K, R]
            scores = logits[p][cand_p] + succ @ (u_p * u_h)
            best = 0
            for k in range(1, top_k):
                if scores[k] > scores[best] or (scores[k] == scores[best] and cand_p[k] < cand_p[best]):
                    best = k
            pred_tok = int(cand_p[best])
            drafts.append(pred_tok)
        return drafts

    def _draft_dspine(self, kv, synced, anchor, count):
        beps = self.meta["dspine.bridge_eps"]
        K = self.meta["dspine.head_topk"]
        n_drafts = min(count, self.block_size - 1)
        B = n_drafts + 1
        h = np.empty((B, self.H), dtype=np.float32)
        h[0] = self.tok_embd[anchor]
        h[1:] = self.tok_embd[self.mask_token_id]

        b_prev = self.w["bridge.prev.weight"]
        b_gate = self.w["bridge.gate.weight"]
        b_gate_b = self.w["bridge.gate.bias"]
        b_pgate = self.w["bridge.predecessor_gate.weight"]
        b_read = self.w["bridge.read.weight"]
        b_early = self.w.get("bridge.early_read.weight")
        b_write = self.w["bridge.feature_write.weight"]  # [L, H, R]
        codebook = self.w["bridge.codebook"]

        sqrt_c = math.sqrt(float(self.meta["dspine.bridge_code_size"]))
        anchor_code = sqrt_c * codebook[anchor]  # [C]

        def layer_bridge_write(l, raw):
            # Mirrors Tencent/DSpine dspine_mlx/bridge.py lines 112-154
            rms = np.sqrt(np.maximum(np.mean(raw * raw, axis=-1, keepdims=True), np.finfo(np.float32).tiny))
            normed = raw / (rms + np.float32(beps))
            read_w = b_early[l] if l + 1 < self.layers else b_read
            projected = normed @ read_w.T  # [B, C]
            proj_norm = np.sqrt(np.sum(projected * projected, axis=-1, keepdims=True))
            codes = sqrt_c * projected / (proj_norm + np.float32(beps))
            codes[0] = anchor_code
            q = codes @ b_gate.T
            s = codes @ b_pgate.T
            v = codes @ b_prev.T
            out = raw.copy()
            if B > 1:
                gate = sigmoid(q[1:] + s[:-1] + b_gate_b)
                delta = (gate * v[:-1]) @ b_write[l].T
                out[1:] = raw[1:] + delta * rms[1:]
            return out, rms, q

        last_pre = None
        last_rms = None
        last_q = None
        for l in range(self.layers):
            xn = rms_norm(h, self.w[f"blk.{l}.attn_norm.weight"], self.eps)
            h = h + self.attention(l, xn, kv[l][0], kv[l][1], synced, causal_block=True)
            h = h + self.ffn(l, h)
            if l + 1 < self.layers:
                h, _, _ = layer_bridge_write(l, h)
            else:
                last_pre = h.copy()
                h, last_rms, last_q = layer_bridge_write(l, h)

        embd = rms_norm(h, self.w["output_norm.weight"], self.eps)
        base_logits = embd @ self.lm_head.T  # [B, V]
        # Candidate top-K for slots 1..n_drafts
        cands = [top_k_indices(base_logits[p + 1], K) for p in range(n_drafts)]

        # Serial last-write refinement over slots 1..n_drafts (mirrors dspine_mlx/propose.py)
        raw_tail = last_pre[1:]  # [n_drafts, H]
        rms_tail = last_rms[1:]  # [n_drafts, 1]
        q_gate = last_q[1:]      # [n_drafts, R]

        drafts = []
        sender_tok = anchor
        for p in range(n_drafts):
            t_code = sqrt_c * codebook[sender_tok]  # [C]
            val = b_prev @ t_code
            gate = sigmoid(b_pgate @ t_code + q_gate[p] + b_gate_b)
            delta = b_write[self.layers - 1] @ (gate * val)
            refined = raw_tail[p] + delta * rms_tail[p, 0]
            normed = rms_norm(refined, self.w["output_norm.weight"], self.eps)
            cand_p = cands[p]
            scores = self.lm_head[cand_p] @ normed
            best = 0
            for k in range(1, K):
                if scores[k] > scores[best] or (scores[k] == scores[best] and cand_p[k] < cand_p[best]):
                    best = k
            sender_tok = int(cand_p[best])
            drafts.append(sender_tok)
        return drafts


def collect_target_trajectories(model_path, arch, backend):
    """Run independent target Reference to get expected greedy tokens & per-layer hidden states."""
    ref = Qwen35Reference(model_path, backend) if arch == "qwen35" else Reference(model_path, backend)
    vocab = ref.w["token_embd.weight"].shape[0] if arch != "qwen35" else ref.weight("token_embd.weight").shape[0]
    prompt = [(i * 13 + 5) % vocab for i in range(21)]
    prompt_hiddens = []
    logits = None
    for tok in prompt:
        logits, _ = ref.decode(tok)
        prompt_hiddens.append(ref.layer_hidden)
    expected = [int(np.argmax(logits))]
    seq_hiddens = list(prompt_hiddens)
    for _ in range(9):
        logits, _ = ref.decode(expected[-1])
        seq_hiddens.append(ref.layer_hidden)
        expected.append(int(np.argmax(logits)))
    if arch == "qwen35":
        embd = ref.weight("token_embd.weight")
        head = ref.weight("output.weight") if "output.weight" in ref.tensors else embd
        cfg = dict(hidden=ref.c["embedding_length"], vocab=vocab, rope_base=ref.c["rope.freq_base"])
    else:
        embd = ref.w["token_embd.weight"]
        head = ref.w["output.weight"]
        cfg = dict(hidden=ref.c["hidden"], vocab=vocab, rope_base=ref.c["rope_base"])
    return cfg, embd, head, prompt, expected, prompt_hiddens, seq_hiddens


def parse_oracle_output(stdout):
    parsed = {}
    for line in stdout.splitlines():
        if line.startswith("DRAFTER_TYPE "):
            parsed["type"] = line.split(" ", 1)[1].strip()
        elif line.startswith("ORACLE_PROMPT_DRAFTS "):
            val = line.split(" ", 1)[1].strip()
            parsed["prompt"] = [int(x) for x in val.split(",") if x]
        elif line.startswith("ORACLE_SEQ_DRAFTS "):
            val = line.split(" ", 1)[1].strip()
            parsed["seq"] = [int(x) for x in val.split(",") if x]
    return parsed


def verify_variant(bin_dir, target_path, target_info, draft_path, meta, tensors, variant,
                   explicit_type, backend, *, conf=0.0, q8_names=(), check_oracle=True, strict_path=True):
    cfg, embd, head, prompt, expected, prompt_hiddens, seq_hiddens = target_info
    oracle_w = write_drafter_gguf(draft_path, meta, tensors, q8_names=q8_names)
    res = run(bin_dir / "tidal-drafter-test", target_path, draft_path, explicit_type, str(conf), backend,
              "1" if strict_path else "0")
    out = parse_oracle_output(res.stdout)
    assert out["type"] == variant, (out, variant)
    if check_oracle:
        oracle = DrafterOracle(meta, oracle_w, embd, head, variant)
        k = min(7, oracle.block_size - 1)
        exp_prompt = oracle.draft(prompt_hiddens, expected[0], k, conf_threshold=conf)
        exp_seq = oracle.draft(seq_hiddens, expected[9], k, conf_threshold=conf)
        assert out["prompt"] == exp_prompt, f"{variant} prompt drafts mismatch: got {out['prompt']} expected {exp_prompt}"
        assert out["seq"] == exp_seq, f"{variant} seq drafts mismatch: got {out['seq']} expected {exp_seq}"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=["cuda", "vulkan"], default="cuda")
    args = parser.parse_args()
    b, backend = args.bin_dir, args.backend

    with tempfile.TemporaryDirectory(prefix="tidal-drafter-") as directory:
        root = Path(directory)

        # 1. Build dummy targets for BOTH qwen4exp (qwen35exp, 4-branch QSA+GDN) and qwen35.
        q4_f32 = root / "qwen4exp-f32.gguf"
        run(b / "tidal-dummy", "--output", q4_f32, "--context", 96, "--type", "f32")
        q4_info = collect_target_trajectories(q4_f32, "qwen4exp", backend)

        q4_q8 = root / "qwen4exp-q8.gguf"
        run(b / "tidal-dummy", "--output", q4_q8, "--context", 96, "--type", "q8_0")
        q4_q8_info = collect_target_trajectories(q4_q8, "qwen4exp", backend)

        q35_meta, q35_tensors = qwen35_fixture(tied=False, explicit=True, mtp=False)
        q35_meta["qwen35.context_length"] = (4, 96)
        q35_f32 = root / "qwen35-f32.gguf"
        write_f32_gguf(q35_f32, q35_meta, q35_tensors)
        q35_info = collect_target_trajectories(q35_f32, "qwen35", backend)

        rng = np.random.default_rng(20261203)

        # 2. DSpark variants on qwen4exp (F32) + independent NumPy oracle checks:
        #    - Vanilla (sample_from_anchor=True, sliding_window=0)
        #    - Vanilla (sample_from_anchor=False, with mask_embd, sliding_window=12)
        #    - Vanilla with d2t reduced draft vocabulary
        #    - Gated Markov head (quantized Q8_0 matrices)
        #    - RNN Markov head + Confidence head (conf=0.0, mid threshold, high threshold)
        m, t = make_dspark(rng, q4_info[0], markov="vanilla", sample_from_anchor=True)
        dspark_vanilla = root / "dspark-vanilla.gguf"
        verify_variant(b, q4_f32, q4_info, dspark_vanilla, m, t, "dspark", "auto", backend)
        verify_variant(b, q4_f32, q4_info, dspark_vanilla, m, t, "dspark", "dspark", backend)

        m, t = make_dspark(rng, q4_info[0], markov="vanilla", sample_from_anchor=False,
                           with_mask_embd=True, sliding_window=12)
        verify_variant(b, q4_f32, q4_info, root / "dspark-mask-swa.gguf", m, t, "dspark", "dspark", backend)

        m, t = make_dspark(rng, q4_info[0], markov="vanilla", with_d2t=True)
        verify_variant(b, q4_f32, q4_info, root / "dspark-d2t.gguf", m, t, "dspark", "dspark", backend)

        m, t = make_dspark(rng, q4_info[0], markov="gated", with_bias=False)
        verify_variant(b, q4_f32, q4_info, root / "dspark-gated-f32.gguf", m, t, "dspark", "dspark", backend)
        q8_mats = [n for n, a in t.items() if a.ndim == 2 and a.shape[-1] % 32 == 0 and n.endswith(".weight")]
        verify_variant(b, q4_f32, q4_info, root / "dspark-gated-q8.gguf", m, t, "dspark", "dspark", backend,
                       q8_names=q8_mats, check_oracle=False, strict_path=False)

        m, t = make_dspark(rng, q4_info[0], markov="rnn", with_conf=True)
        dspark_rnn = root / "dspark-rnn-conf.gguf"
        full_out = verify_variant(b, q4_f32, q4_info, dspark_rnn, m, t, "dspark", "dspark", backend, conf=0.0)
        mid_out = verify_variant(b, q4_f32, q4_info, dspark_rnn, m, t, "dspark", "dspark", backend, conf=0.55)
        high_out = verify_variant(b, q4_f32, q4_info, dspark_rnn, m, t, "dspark", "dspark", backend, conf=0.9999)
        assert len(high_out["prompt"]) <= len(mid_out["prompt"]) <= len(full_out["prompt"])

        # 3. DFlash2 on qwen4exp (F32, Q8_0 target, and sliding window):
        m, t = make_dflash2(rng, q4_info[0], sliding_window=14)
        dflash2_path = root / "dflash2.gguf"
        verify_variant(b, q4_f32, q4_info, dflash2_path, m, t, "dflash2", "auto", backend)
        verify_variant(b, q4_f32, q4_info, dflash2_path, m, t, "dflash2", "dflash2", backend)
        # Quantized target model (Q8_0) with DFlash2 drafter:
        verify_variant(b, q4_q8, q4_q8_info, dflash2_path, m, t, "dflash2", "dflash2", backend, check_oracle=False)

        # 4. DSpine on qwen4exp (F32, 2 layers with early_read, and sliding window):
        m, t = make_dspine(rng, q4_info[0], layers=2, sliding_window=14)
        dspine_path = root / "dspine.gguf"
        verify_variant(b, q4_f32, q4_info, dspine_path, m, t, "dspine", "auto", backend)
        verify_variant(b, q4_f32, q4_info, dspine_path, m, t, "dspine", "dspine", backend)
        # Single-layer DSpine (no early_read tensor):
        m1, t1 = make_dspine(rng, q4_info[0], layers=1)
        verify_variant(b, q4_f32, q4_info, root / "dspine-1l.gguf", m1, t1, "dspine", "dspine", backend)

        # 5. All three drafters on native qwen35 target model + NumPy oracle checks:
        for variant, maker in [
            ("dspark", lambda: make_dspark(rng, q35_info[0], markov="rnn", with_conf=True)),
            ("dflash2", lambda: make_dflash2(rng, q35_info[0])),
            ("dspine", lambda: make_dspine(rng, q35_info[0])),
        ]:
            m, t = maker()
            verify_variant(b, q35_f32, q35_info, root / f"q35-{variant}.gguf", m, t, variant, "auto", backend)

        # 6. End-to-end tidal-cli verification for all three drafters (including --repeat 2 & JSON stats):
        prompt_csv = ",".join(map(str, q4_info[3]))
        plain_json = root / "cli-plain.json"
        run(b / "tidal-cli", "--model", q4_f32, "--backend", backend, "--context", 96,
            "--tokens", prompt_csv, "--steps", 10, "--logits", 0, "--json", plain_json)
        plain_gen = json.loads(plain_json.read_text())["generated"]

        for name, dpath in [("dspark", dspark_vanilla), ("dflash2", dflash2_path), ("dspine", dspine_path)]:
            cli_json = root / f"cli-{name}.json"
            run(b / "tidal-cli", "--model", q4_f32, "--backend", backend, "--context", 96,
                "--tokens", prompt_csv, "--steps", 10, "--repeat", 2, "--logits", 0,
                "--draft-tokens", 5, "--draft-model", dpath, "--drafter", name, "--json", cli_json)
            data = json.loads(cli_json.read_text())
            assert data["generated"] == plain_gen, f"tidal-cli {name} generated mismatch"
            assert data["statistics"]["block_drafts"] > 0 and data["statistics"]["mtp_drafts"] == 0

        # 7. Strict negative / rejection tests:
        bad = root / "bad.gguf"
        m_good, t_good = make_dspark(rng, q4_info[0])

        # Wrong architecture
        write_drafter_gguf(bad, dict(m_good, **{"general.architecture": (8, "llama")}), t_good)
        run(b / "tidal-drafter-test", q4_f32, bad, "auto", "0", backend, ok=False)

        # Missing required tensor
        write_drafter_gguf(bad, m_good, {k: v for k, v in t_good.items() if k != "fc.weight"})
        run(b / "tidal-drafter-test", q4_f32, bad, "auto", "0", backend, ok=False)

        # Extra unexpected tensor
        write_drafter_gguf(bad, m_good, dict(t_good, **{"unexpected.weight": np.ones((4,), np.float32)}))
        run(b / "tidal-drafter-test", q4_f32, bad, "auto", "0", backend, ok=False)

        # Explicit --drafter mismatch
        run(b / "tidal-drafter-test", q4_f32, dspark_vanilla, "dspine", "0", backend, ok=False)
        run(b / "tidal-drafter-test", q4_f32, dspine_path, "dflash2", "0", backend, ok=False)

        # Out-of-range and duplicate target_layers
        for bad_layers in ([0, 99], [1, 1]):
            write_drafter_gguf(bad, dict(m_good, **{"dflash.target_layers": (9, (5, bad_layers))}), t_good)
            run(b / "tidal-drafter-test", q4_f32, bad, "auto", "0", backend, ok=False)

        # DSpine with draft_block_causal = false
        m_sp, t_sp = make_dspine(rng, q4_info[0])
        write_drafter_gguf(bad, dict(m_sp, **{"dspine.draft_block_causal": (7, False)}), t_sp)
        run(b / "tidal-drafter-test", q4_f32, bad, "dspine", "0", backend, ok=False)

        # Confidence threshold > 0 without conf_proj
        run(b / "tidal-drafter-test", q4_f32, dspark_vanilla, "dspark", "0.5", backend, ok=False)
        run(b / "tidal-drafter-test", q4_f32, dflash2_path, "dflash2", "0.5", backend, ok=False)

        # Invalid d2t out-of-range
        m_d2t, t_d2t = make_dspark(rng, q4_info[0], with_d2t=True)
        bad_d2t = t_d2t["d2t"].copy()
        bad_d2t[0] = q4_info[0]["vocab"]
        write_drafter_gguf(bad, m_d2t, dict(t_d2t, **{"d2t": bad_d2t}))
        run(b / "tidal-drafter-test", q4_f32, bad, "dspark", "0", backend, ok=False)

        # CLI flag rejection: mutual exclusion and missing dependencies
        run(b / "tidal-cli", "--model", q4_f32, "--backend", backend, "--draft-model", dspark_vanilla, ok=False)
        run(b / "tidal-cli", "--model", q4_f32, "--backend", backend, "--draft-tokens", 3,
            "--mtp", "mtp", "--draft-model", dspark_vanilla, "--logits", 0, ok=False)
        run(b / "tidal-cli", "--model", q4_f32, "--backend", backend, "--drafter", "dspark", ok=False)

        print(f"{backend}: DSpark (vanilla/gated/rnn/conf/d2t/mask/q8), DFlash2, DSpine dummy + oracle tests passed",
              flush=True)


if __name__ == "__main__":
    main()
