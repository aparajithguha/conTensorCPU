"""Writes a tiny gpt-oss model with random weights and gpt-oss's attention shapes. Not a pretrained model."""
import struct
import sys

import numpy as np

EMB, VOCAB, EXPERTS, LAYERS = 256, 512, 8, 6
rng = np.random.default_rng(5)
# "mxfp4": as "bf16", with the expert weights in 4 bits (MXFP4), which is what gpt-oss ships.
# "bf16": attention and output weights as BF16, like gpt-oss in Ollama. "bf16-as-f32": the same
# values stored as F32, which the original code multiplies without rounding anything: the reference.
MODE = sys.argv[2] if len(sys.argv) > 2 else "f32"
# a third argument names a file: give the model a word list with several scripts, and write there which
# words ATE_ENGLISH=1 has to leave out (one byte a word, 1 = scored)
KEEP_FILE = sys.argv[3] if len(sys.argv) > 3 else None


def string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def pair(key, kind, value):
    body = string(value) if kind == 8 else struct.pack({4: "<I", 6: "<f"}[kind], value)
    return string(key) + struct.pack("<I", kind) + body


# Every expert is used. Picking only some makes the output jump when two experts are nearly tied, and
# rounding noise then looks like an attention error (seen once: 6.8e-5 between 2nd and 3rd, score off by 0.33).
meta = [pair("general.architecture", 8, "gpt-oss"), pair("tokenizer.ggml.model", 8, "none"),
        pair("gpt-oss.vocab_size", 4, VOCAB), pair("gpt-oss.rope.scaling.type", 8, "yarn")]
ints = {"attention.head_count": 64, "attention.head_count_kv": 8, "attention.key_length": 64,
        "attention.value_length": 64, "attention.sliding_window": 128, "block_count": LAYERS, "context_length": 8192,
        "embedding_length": EMB, "expert_count": EXPERTS, "expert_used_count": EXPERTS, "expert_feed_forward_length": EMB,
        "feed_forward_length": EMB, "rope.scaling.original_context_length": 4096}
meta += [pair("gpt-oss." + key, 4, value) for key, value in ints.items()]
meta += [pair("gpt-oss." + key, 6, value) for key, value in
         (("attention.layer_norm_rms_epsilon", 1e-5), ("rope.freq_base", 150000.0), ("rope.scaling.factor", 32.0))]


def array(key, kind, items):
    enc = {8: string, 6: lambda v: struct.pack("<f", v), 5: lambda v: struct.pack("<i", v)}[kind]
    return string(key) + struct.pack("<IIQ", 9, kind, len(items)) + b"".join(enc(v) for v in items)


def byte_token(b):
    return "<0x%02X>" % b


if KEEP_FILE:
    # (text, scored): Latin words and symbols stay; words of other scripts go
    samples = [("cat", 1), ("caf\u00e9", 1), ("123", 1), ("+=", 1), ("\U0001F600", 1), ("\u03bb", 1), ("\u3002", 1),
               ("\u043c\u0438\u0440", 0), ("\u4e2d\u6587", 0), ("\u03ba\u03b1\u03b9", 0), ("\u0928\u092e", 0),
               ("\u0c24\u0c46", 0), ("\u0645\u0631", 0), ("\ud55c", 0), ("\u3053\u3093", 0), ("ok \u4e2d", 0)]
    # BF16 exponents aside, what matters is that skipped and kept rows are mixed, in long and short runs
    words = [("<unk>", 2, 1), ("<s>", 3, 1), ("</s>", 3, 1)] + [(byte_token(b), 6, 1) for b in range(256)]
    words += [("", 5, 0)] * 5  # unused entries
    i = 0
    while len(words) < VOCAB:
        text, keep = samples[(i * 7 + i // 5) % len(samples)] if i % 40 < 30 else ("w", 1)
        words.append(("\u2581%s%d" % (text, i), 1, keep))
        i += 1
    # a lone byte from the middle of a character (0x80-0xBF) is kept; the first byte of another script is not
    for b in range(256):
        if 0xE3 <= b <= 0xED or 0xD0 <= b <= 0xD3 or 0xD6 <= b <= 0xDF or b == 0xE0:
            words[3 + b] = (byte_token(b), 6, 0)
    open(KEEP_FILE, "wb").write(bytes(keep for _, _, keep in words))
    meta = [m for m in meta if not m.startswith(string("tokenizer.ggml.model"))]
    meta += [pair("tokenizer.ggml.model", 8, "llama"), array("tokenizer.ggml.tokens", 8, [w for w, _, _ in words]),
             array("tokenizer.ggml.scores", 6, [0.0] * VOCAB), array("tokenizer.ggml.token_type", 5, [t for _, t, _ in words]),
             pair("tokenizer.ggml.bos_token_id", 4, 1), pair("tokenizer.ggml.eos_token_id", 4, 2),
             pair("tokenizer.ggml.unknown_token_id", 4, 0)]

tensors = []


def add(name, *dims):
    size = int(np.prod(dims))
    if name.endswith("norm.weight"):
        data = np.ones(size, np.float32)
    elif name.endswith(".bias"):
        data = np.zeros(size, np.float32)
    else:
        spread = 0.12 if ("attn_q" in name or "attn_k" in name) else 0.06
        data = (rng.standard_normal(size) * spread).astype(np.float32)
    tensors.append((name, dims, data))


add("token_embd.weight", EMB, VOCAB)
add("output_norm.weight", EMB)
add("output.weight", EMB, VOCAB)
for i in range(LAYERS):
    blk = f"blk.{i}."
    add(blk + "attn_norm.weight", EMB)
    add(blk + "post_attention_norm.weight", EMB)
    for part, width in (("attn_q", 64 * 64), ("attn_k", 8 * 64), ("attn_v", 8 * 64)):
        add(blk + part + ".weight", EMB, width)
        add(blk + part + ".bias", width)
    add(blk + "attn_output.weight", 64 * 64, EMB)
    add(blk + "attn_output.bias", EMB)
    add(blk + "attn_sinks.weight", 64)
    add(blk + "ffn_gate_inp.weight", EMB, EXPERTS)
    add(blk + "ffn_gate_inp.bias", EXPERTS)
    for part, rows_in, rows_out in (("ffn_gate_exps", EMB, EMB), ("ffn_down_exps", EMB, EMB), ("ffn_up_exps", EMB, EMB)):
        add(blk + part + ".weight", rows_in, rows_out, EXPERTS)
        add(blk + part + ".bias", rows_out, EXPERTS)

shared = lambda name: name == "output.weight" or any("attn_%s.weight" % p in name for p in ("q", "k", "v", "output"))
if MODE != "f32":
    for i, (name, dims, data) in enumerate(tensors):
        if shared(name):
            bits = ((data.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)  # round to BF16
            tensors[i] = (name, dims, bits if MODE == "bf16" or MODE.startswith("bf16-mxfp4") else (bits.astype(np.uint32) << 16).view(np.float32))
def mxfp4(values):
    # blocks of 32: one exponent byte, then 16 bytes holding values j and j+16 in the low and high half
    table = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)
    x = values.reshape(-1, 32)
    top = np.abs(x).max(1)
    e = np.where(top > 0, np.floor(np.log2(np.where(top > 0, top, 1))) - 2 + 127, 0)
    step = np.exp2(e - 128).astype(np.float32)
    code = np.abs(x[:, :, None] - table[None, None, :] * step[:, None, None]).argmin(2).astype(np.uint8)
    block = np.empty((len(x), 17), np.uint8)
    block[:, 0] = e
    block[:, 1:] = code[:, :16] | (code[:, 16:] << 4)
    return block


# "bf16-mxfp4": both at once, the layout of gpt-oss, so that all of ATE's reading loops run
if "mxfp4" in MODE:
    for i, (name, dims, data) in enumerate(tensors):
        if name.endswith("_exps.weight"):
            tensors[i] = (name, dims, mxfp4(data))


def q4_0(values):
    # ggml's quantize_row_q4_0_ref: blocks of 32, an FP16 scale, then values j and j+16 in one byte
    x = values.reshape(-1, 32)
    big = x[np.arange(len(x)), np.abs(x).argmax(1)]  # the value furthest from zero, with its sign
    d = (big / np.float32(-8)).astype(np.float32)
    inv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
    code = np.minimum(15, (x * inv[:, None] + np.float32(8.5)).astype(np.int8)).astype(np.uint8)
    block = np.empty((len(x), 18), np.uint8)
    block[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    block[:, 2:] = code[:, :16] | (code[:, 16:] << 4)
    return block


def q8_0(values):
    # ggml's quantize_row_q8_0_ref: blocks of 32, an FP16 scale, then 32 signed bytes
    x = values.reshape(-1, 32)
    top = np.abs(x).max(1).astype(np.float32)
    d = (top / np.float32(127)).astype(np.float32)
    inv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
    scaled = x * inv[:, None]
    code = (np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))).astype(np.int8)
    block = np.empty((len(x), 34), np.uint8)
    block[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    block[:, 2:] = code.view(np.uint8)
    return block


# "...-q4", "...-q8": the attention weights stored that way, as a model file would hold them: the
# reference for ATE_ATTN_BITS
GGUF_TYPE = {}
for i, (name, dims, data) in enumerate(tensors):
    if MODE.endswith(("-q4", "-q8")) and shared(name) and name != "output.weight":
        values = (data.astype(np.uint32) << 16).view(np.float32) if data.dtype == np.uint16 else data
        tensors[i] = (name, dims, (q4_0 if MODE.endswith("-q4") else q8_0)(values))
        GGUF_TYPE[name] = 2 if MODE.endswith("-q4") else 8
# "...-wq8": the word table in 8 bits, as Qwen's and Gemma's files store theirs in a packed format
if MODE.endswith("-wq8"):
    for i, (name, dims, data) in enumerate(tensors):
        if name == "output.weight":
            values = (data.astype(np.uint32) << 16).view(np.float32) if data.dtype == np.uint16 else data
            tensors[i] = (name, dims, q8_0(values))
            GGUF_TYPE[name] = 8
infos, offset = b"", 0
for name, dims, data in tensors:
    infos += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
    infos += struct.pack("<IQ", GGUF_TYPE.get(name, {np.uint16: 30, np.uint8: 39}.get(data.dtype.type, 0)), offset)
    offset += (data.nbytes + 31) // 32 * 32
head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta) + infos
with open(sys.argv[1], "wb") as out:
    out.write(head + b"\0" * (-len(head) % 32))
    for _, _, data in tensors:
        out.write(data.tobytes() + b"\0" * (-data.nbytes % 32))
