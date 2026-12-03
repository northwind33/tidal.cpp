# Speculative decoding, MTP, and block-diffusion drafters

With a GPU backend and CPU KV, `Options::max_draft_tokens > 0` enables speculative
decoding. `Engine::verify(token, drafts)` consumes `token` and checks up to
`max_draft_tokens` drafted continuations in one [hybrid batch](prefill.md#hybrid-batches).
`Engine::draft(token, count)` produces those drafts either from the model's MTP
block (`Options::mtp`) or from an external block-diffusion drafter GGUF
(`Options::draft_model`: **DSpark**, **DSpine**, or **DFlash2**).

```cpp
tidal::Options options{"cuda", 0, 6};
options.max_draft_tokens = 3;
options.mtp = true;                          // model's own MTP block, or:
options.mtp_model = "Qwen3.8-27B-MTP.gguf";  // sidecar with only the MTP tensors
tidal::Engine engine(model, options);
engine.prefill(prompt, false);
int32_t token = engine.sample();
for (;;) {
    auto emitted = engine.verify(token, engine.draft(token, 3));
    // emitted: accepted drafts, then one sampled token that is not yet consumed
    token = emitted.back();
}
```

## Acceptance

Verification samples the batch's positions in order with the decode sampler
(temperature, top-k/p, penalties and the same random stream). A draft is
accepted while it equals the sample at its position. The first sample that is
not an accepted draft ends the call and becomes the next `token`. For a
deterministic drafter such as greedy MTP, the emitted sequence has the same
distribution as `decode` + `sample`. With greedy sampling it is the same
sequence, up to rounding: the batch's matrix products round differently from
single-token decode, so a near-tie between the two highest logits may resolve
differently.

## Rollback

A verification batch advances every layer over all `1 + drafts` positions.
Rejected positions are undone after sampling:

- CPU KV rows are truncated.
- GDN layers run `gated_delta_net` with one state snapshot per position (slot
  `s` is the state `s` tokens before the last). The batch keeps the snapshots
  and the convolution history, so the state of any accepted length is
  restored by copies.
- QSA keeps the batch's raw index rows from the start of the first block and
  rebuilds the ring of the accepted length. Index-cache rows of blocks that a
  rejected position completed stay masked until their block completes again.
- The last consumed position's logits and hidden row are installed.

PLE models are not supported.

## MTP

The Qwen3-Next/Qwen3.5 MTP block predicts token `i + 2` from the main model's
final-normed hidden state at position `i` and the embedding of token `i + 1`:
`eh_proj(concat(enorm(embed), hnorm(hidden)))`, one full-attention decoder
layer, `shared_head_norm`, then the main output head. Its KV is a persistent
device cache over all positions, attended with FlashAttention.

MTP KV rows are written when the next token of a position is known:

- in layer-major prefill, from the batch's final hidden rows;
- in hybrid batches and verification, inside the head segment (rows past the
  accepted length are dropped);
- after a single decode, for the previous position.

The last consumed position waits as a backlog row until `draft` receives its
next token. Recursive drafts feed the block its own output and greedy token;
their KV rows are speculative and dropped. Prompt-cache snapshots include the
MTP position and backlog row.

## MTP weights

A GGUF converted with its MTP block (`<arch>.nextn_predict_layers = 1`) is used
directly with `mtp = true`. Some conversions omit the block. A sidecar GGUF then
supplies it: `general.architecture = qwen35`, `tidal.mtp_sidecar = true`,
`qwen35.block_count` = model blocks + 1, and the tensors of block
`<model blocks>` under llama.cpp's names:

| HF name | GGUF name (`blk.N.`) |
|---|---|
| `mtp.fc` | `nextn.eh_proj` |
| `mtp.pre_fc_norm_embedding` / `_hidden` | `nextn.enorm` / `nextn.hnorm` |
| `mtp.norm` | `nextn.shared_head_norm` |
| `mtp.layers.0.input_layernorm` / `post_attention_layernorm` | `attn_norm` / `post_attention_norm` |
| `mtp.layers.0.self_attn.{q,k,v,o}_proj`, `{q,k}_norm` | `attn_{q,k,v,output}`, `attn_{q,k}_norm` |
| `mtp.layers.0.mlp.{gate,up,down}_proj` | `ffn_{gate,up,down}` |

RMSNorm gammas are stored as `1 + w` in F32, as llama.cpp's qwen35 converter
does. Matrices keep their checkpoint type.

`tidal-cli --draft-tokens N --mtp mtp|SIDECAR.gguf --logits 0` generates
speculatively with MTP.

## Block-diffusion drafters (DSpark, DSpine, DFlash2)

> **Validation status — NOT validated on real models:** Real drafter weights for
> `qwen35exp` / `qwen4exp` target models are not yet available. Support for
> `dspark`, `dspine`, and `dflash2` has **only** been verified via static checks,
> strict GGUF schema validation, and synthetic dummy-model / independent NumPy
> reference-oracle tests (`tests/test_drafter.py`). It has **not** been validated
> against real trained drafter checkpoints or real target weights.

### Usage

`Options::draft_model` is mutually exclusive with `Options::mtp` and requires
`Options::max_draft_tokens > 0` (currently incompatible with `Options::cache_store`
and PLE models):

```cpp
tidal::Options options{"cuda", 0, 6};
options.max_draft_tokens = 7;
options.draft_model = "drafter.gguf";
options.draft_type = tidal::DrafterType::Auto;   // Auto | DSpark | DSpine | DFlash2
options.draft_confidence_threshold = 0.0f;       // optional DSpark confidence pruning [0, 1)
tidal::Engine engine(model, options);
// engine.has_drafter(), engine.drafter_info(), engine.statistics().block_drafts
```

CLI and server flags:

```sh
tidal-cli --model target.gguf --draft-model drafter.gguf \
  --drafter auto|dspark|dspine|dflash2 --draft-tokens 7 \
  [--draft-confidence 0.5] --logits 0 --steps 32

tidal-server --model target.gguf --draft-model drafter.gguf \
  --drafter auto|dspark|dspine|dflash2 --draft-tokens 7 \
  [--draft-confidence 0.5]
```

`GET /props` reports drafter metadata under `speculative.drafter`, and
`GET /placement?component=draft` reports drafter weight and KV cache residency.

### Shared DFlash context conditioning

All three drafters share the DFlash target-feature conditioning pipeline:

- At each target layer listed in `<arch>.target_layers` (0-based), the engine
  captures the post-layer hidden state across layer-major prefill, hybrid batch
  prefill, single-token decode, and speculative verification (committing only the
  accepted+bonus positions after rollback).
- For multi-branch `qwen4exp` targets (`branches > 1`), captured target-layer
  states are currently collapsed by taking the uniform mean across residual
  branches. Because no real `qwen35exp`/`qwen4exp` drafter checkpoints exist yet,
  this collapse convention is provisional and unvalidated on real weights.
- Captured features (`[K * hidden]`) are fused via `enc.output_norm(fc(feats))`,
  projected through each drafter layer's `attn_k`/`attn_v` (with `attn_k_norm`
  and NeoX RoPE), and appended to a persistent per-layer device KV cache.
- Because context KV is strictly position-local and draft-block KV is transient
  (written at `[synced, synced + B)` without advancing `synced`), redrafting is
  idempotent and prompt-cache rollback rewinds drafter state cleanly via
  truncation.

### Variant details and GGUF schema

All three variants accept `general.architecture` of `dflash` (DSpark, DFlash2)
or `dspine` (DSpine), require standard DFlash backbone metadata
(`block_count`, `embedding_length`, `feed_forward_length`,
`attention.head_count`, `attention.head_count_kv`, optional `attention.key_length`,
`attention.layer_norm_rms_epsilon`, `rope.freq_base`, `attention.sliding_window`,
`block_size`, `target_layers`, `mask_token_id`), and share backbone tensors
(`fc.weight`, `enc.output_norm.weight`, `output_norm.weight`, and per-layer
`blk.i.{attn_norm,attn_q,attn_k,attn_v,attn_output,attn_q_norm,attn_k_norm,ffn_norm,ffn_gate,ffn_up,ffn_down}.weight`).
`token_embd.weight` and `output.weight` are optional unless `d2t` is present, and
borrow the target model's weights when omitted.

| Variant | Metadata keys | Additional tensors | Drafting algorithm |
|---|---|---|---|
| **DSpark** | `dflash.sample_from_anchor` (default `true`), `dflash.markov_head_type` (`vanilla` \| `gated` \| `rnn`) | `markov_w1.weight`, `markov_w2.weight`, optional `markov_w2.bias`, `markov_gate_proj.{weight,bias}` (Gated), `joint_proj.{weight,bias}` (RNN), `conf_proj.{weight,bias}` (Confidence), `mask_embd.weight`, `d2t` (I64 reduced vocab) | Bidirectional block attention + sequential Markov head (`Vanilla`, `Gated`, or `RNN`) with optional per-position confidence pruning (`--draft-confidence`). |
| **DFlash2** | `dflash.conv_kernel_size`, `dflash.conv_group_size`, `dflash.selector_rank`, `dflash.selector_top_k` | Per-layer `blk.i.{attn,ffn}_conv_base` and `blk.i.{attn,ffn}_conv_proj.weight`; global `selector_predecessor.weight`, `selector_successor.weight`, `selector_hidden.weight` | Bidirectional block attention with grouped dynamic causal convolutions around attention and FFN + bilinear top-K candidate selector and deterministic greedy path walk. |
| **DSpine** | `dspine.draft_block_causal` (must be `true`), `dspine.bridge_code_size`, `dspine.bridge_rank`, `dspine.bridge_eps`, `dspine.head_topk` (power of 2 in `[2, 64]`) | `bridge.prev.weight`, `bridge.gate.{weight,bias}`, `bridge.predecessor_gate.weight`, `bridge.read.weight`, `bridge.early_read.weight` (when `layers > 1`), `bridge.feature_write.weight`, `bridge.codebook` | Causal block attention + layer-wise `DSpineCodeBridge` adjacent causal injection + serial last-write refinement over top-K candidates. |
