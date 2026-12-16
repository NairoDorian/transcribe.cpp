#!/usr/bin/env python3
"""Losslessly repackage a single-file audiocpp Confucius4-R2T2 GGUF (1.7B or 0.6B)
into a llama.cpp-compatible split pair:
  1. <out_lm>.gguf     (general.architecture = qwen3vl, 310 tensors)
  2. <out_mmproj>.gguf (general.architecture = clip, clip.has_audio_encoder = true,
                        398 tensors for 1.7B / 302 tensors for 0.6B)

Uses a fast binary mmap GGUF reader (avoids slow Python-list unpacking of the 18 MB
audiocpp.embedded_files.data uint8 array) and copies all quantized 2D weight blocks
byte-for-byte with ZERO re-quantization loss.

Usage:
    uv run --project scripts/envs/qwen3_asr scripts/quant/export_r2t2_llamacpp.py \
        --input models/r2t2-1.7b/r2t2-1.7b-q4_k_m.gguf \
        --out-lm models/r2t2-1.7b/llama.cpp/Confucius4-R2T2-1.7B-Q4_K_M.gguf \
        --out-mmproj models/r2t2-1.7b/llama.cpp/mmproj-Confucius4-R2T2-1.7B-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# Unconditional system block Jinja template required by Confucius4-R2T2 in llama.cpp (--jinja).
R2T2_CHAT_TEMPLATE = (
    "{%- set ns = namespace(system_text='') -%}\n"
    "{%- for m in messages -%}\n"
    "  {%- if m.role == 'system' -%}\n"
    "    {%- if m.content is string -%}\n"
    "      {%- set ns.system_text = ns.system_text + m.content -%}\n"
    "    {%- else -%}\n"
    "      {%- for c in m.content -%}\n"
    "        {%- if c.type == 'text' and (c.text is defined) -%}\n"
    "          {%- set ns.system_text = ns.system_text + c.text -%}\n"
    "        {%- endif -%}\n"
    "      {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "  {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- set ns2 = namespace(user_text='') -%}\n"
    "{%- for m in messages -%}\n"
    "  {%- if m.role != 'system' -%}\n"
    "    {%- if m.content is string -%}\n"
    "      {%- set ns2.user_text = ns2.user_text + m.content -%}\n"
    "    {%- else -%}\n"
    "      {%- for c in m.content -%}\n"
    "        {%- if c.type == 'audio' or ('audio' in c) or ('audio_url' in c) -%}\n"
    "          {%- set ns2.user_text = ns2.user_text + '<__media__>' -%}\n"
    "        {%- elif c.type == 'text' and (c.text is defined) -%}\n"
    "          {%- set ns2.user_text = ns2.user_text + c.text -%}\n"
    "        {%- endif -%}\n"
    "      {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "  {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{{- '<|im_start|>system\\n' + ns.system_text + '<|im_end|>\\n' -}}\n"
    "{{- '<|im_start|>user\\n' + ns2.user_text + '<|im_end|>\\n' -}}\n"
    "{%- if add_generation_prompt -%}\n"
    "{{- '<|im_start|>assistant\\n' -}}\n"
    "{%- endif -%}\n"
)

_SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class FastTensor:
    name: str
    dims: tuple[int, ...]  # GGML order (ne0, ne1, ...)
    qtype: gguf.GGMLQuantizationType
    offset: int  # relative to data_start
    nbytes: int


def read_audiocpp_gguf(mm: mmap.mmap) -> tuple[dict[str, bytes], list[FastTensor], int]:
    """Parse audiocpp GGUF header in <5ms, extracting embedded sidecars and tensor table."""
    assert mm[:4] == b"GGUF", "Not a GGUF file"
    _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
    pos = 24

    def rstr() -> str:
        nonlocal pos
        ln = struct.unpack_from("<Q", mm, pos)[0]
        pos += 8
        s = mm[pos : pos + ln].decode("utf-8", errors="replace")
        pos += ln
        return s

    def skip_val(t: int) -> None:
        nonlocal pos
        if t == 8:
            ln = struct.unpack_from("<Q", mm, pos)[0]
            pos += 8 + ln
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            if et in _SCALAR_SZ:
                pos += cnt * _SCALAR_SZ[et]
            else:
                for _ in range(cnt):
                    skip_val(et)
        else:
            pos += _SCALAR_SZ[t]

    alignment = 32
    emb_names: list[str] = []
    emb_offsets: list[int] = []
    emb_data: bytes = b""

    for _ in range(n_kv):
        k = rstr()
        t = struct.unpack_from("<I", mm, pos)[0]
        pos += 4
        if k == "general.alignment" and t in _SCALAR_FMT:
            alignment = int(struct.unpack_from(_SCALAR_FMT[t], mm, pos)[0])
            pos += _SCALAR_SZ[t]
        elif k == "audiocpp.embedded_files.names" and t == 9:
            et, cnt = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            assert et == 8
            emb_names = [rstr() for _ in range(cnt)]
        elif k == "audiocpp.embedded_files.offsets" and t == 9:
            et, cnt = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            assert et == 10
            emb_offsets = list(struct.unpack_from(f"<{cnt}Q", mm, pos))
            pos += cnt * 8
        elif k == "audiocpp.embedded_files.data" and t == 9:
            et, cnt = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            assert et == 0
            emb_data = mm[pos : pos + cnt]
            pos += cnt
        else:
            skip_val(t)

    embedded: dict[str, bytes] = {}
    for i, name in enumerate(emb_names):
        start = emb_offsets[i]
        end = emb_offsets[i + 1] if i + 1 < len(emb_offsets) else len(emb_data)
        embedded[name] = emb_data[start:end]

    tensors: list[FastTensor] = []
    for _ in range(n_tensors):
        name = rstr()
        nd = struct.unpack_from("<I", mm, pos)[0]
        pos += 4
        dims = struct.unpack_from(f"<{nd}Q", mm, pos)
        pos += 8 * nd
        tt, off = struct.unpack_from("<IQ", mm, pos)
        pos += 12
        qtype = gguf.GGMLQuantizationType(tt)
        blck, tsz = gguf.GGML_QUANT_SIZES[qtype]
        nelems = 1
        for d in dims:
            nelems *= d
        nbytes = (nelems // blck) * tsz
        tensors.append(FastTensor(name=name, dims=dims, qtype=qtype, offset=off, nbytes=nbytes))

    data_start = (pos + alignment - 1) // alignment * alignment
    return embedded, tensors, data_start


def raw_to_f32(raw: bytes, dims: tuple[int, ...], qtype: gguf.GGMLQuantizationType) -> np.ndarray:
    shape = tuple(int(d) for d in reversed(dims))
    if qtype == gguf.GGMLQuantizationType.F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if qtype == gguf.GGMLQuantizationType.F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
    if qtype == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).copy()
    raise ValueError(f"Expected float tensor, got {qtype}")


def raw_to_f16(raw: bytes, dims: tuple[int, ...], qtype: gguf.GGMLQuantizationType) -> np.ndarray:
    shape = tuple(int(d) for d in reversed(dims))
    if qtype == gguf.GGMLQuantizationType.F16:
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
    return raw_to_f32(raw, dims, qtype).astype(np.float16)


def make_sinusoidal_pos_emb(max_source_positions: int, d_model: int) -> np.ndarray:
    half = d_model // 2
    log_inc = math.log(10000.0) / (half - 1)
    inv_ts = np.exp(-log_inc * np.arange(half, dtype=np.float64))
    pos = np.arange(max_source_positions, dtype=np.float64)[:, None] * inv_ts[None, :]
    emb = np.concatenate([np.sin(pos), np.cos(pos)], axis=1).astype(np.float32)
    return np.ascontiguousarray(emb)


def add_tensor_fast(
    writer: gguf.GGUFWriter,
    dst_name: str,
    mm: mmap.mmap,
    data_start: int,
    t: FastTensor,
    *,
    force_f32: bool = False,
    force_f16: bool = False,
    reshape_f32: tuple[int, ...] | None = None,
) -> None:
    s = data_start + t.offset
    raw = mm[s : s + t.nbytes]
    if force_f32:
        arr = raw_to_f32(raw, t.dims, t.qtype)
        if reshape_f32 is not None:
            arr = arr.reshape(reshape_f32)
        writer.add_tensor(dst_name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
        return
    if force_f16:
        arr = raw_to_f16(raw, t.dims, t.qtype)
        writer.add_tensor(dst_name, arr, raw_dtype=gguf.GGMLQuantizationType.F16)
        return
    blck, tsz = gguf.GGML_QUANT_SIZES[t.qtype]
    row_bytes = (int(t.dims[0]) // blck) * tsz
    byte_shape = tuple(int(d) for d in reversed(t.dims[1:])) + (row_bytes,)
    arr_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(byte_shape)
    writer.add_tensor(dst_name, arr_u8, raw_dtype=t.qtype)


def map_lm_name(src_name: str) -> tuple[str, bool] | None:
    if src_name == "thinker.model.embed_tokens.weight":
        return ("token_embd.weight", False)
    if src_name == "thinker.model.norm.weight":
        return ("output_norm.weight", True)
    m = re.match(r"^thinker\.model\.layers\.(\d+)\.(.+)$", src_name)
    if not m:
        return None
    i, rest = m.group(1), m.group(2)
    table = {
        "input_layernorm.weight": (f"blk.{i}.attn_norm.weight", True),
        "post_attention_layernorm.weight": (f"blk.{i}.ffn_norm.weight", True),
        "self_attn.q_norm.weight": (f"blk.{i}.attn_q_norm.weight", True),
        "self_attn.k_norm.weight": (f"blk.{i}.attn_k_norm.weight", True),
        "self_attn.q_proj.weight": (f"blk.{i}.attn_q.weight", False),
        "self_attn.k_proj.weight": (f"blk.{i}.attn_k.weight", False),
        "self_attn.v_proj.weight": (f"blk.{i}.attn_v.weight", False),
        "self_attn.o_proj.weight": (f"blk.{i}.attn_output.weight", False),
        "mlp.gate_proj.weight": (f"blk.{i}.ffn_gate.weight", False),
        "mlp.up_proj.weight": (f"blk.{i}.ffn_up.weight", False),
        "mlp.down_proj.weight": (f"blk.{i}.ffn_down.weight", False),
    }
    return table.get(rest)


def map_mmproj_name(src_name: str) -> tuple[str, str] | None:
    conv_w = re.match(r"^thinker\.audio_tower\.conv2d([123])\.weight$", src_name)
    if conv_w:
        return (f"a.conv2d.{conv_w.group(1)}.weight", "f16")
    conv_b = re.match(r"^thinker\.audio_tower\.conv2d([123])\.bias$", src_name)
    if conv_b:
        return (f"a.conv2d.{conv_b.group(1)}.bias", "conv_bias")
    simple = {
        "thinker.audio_tower.conv_out.weight": ("a.conv_out.weight", "raw"),
        "thinker.audio_tower.ln_post.weight": ("a.post_ln.weight", "f32"),
        "thinker.audio_tower.ln_post.bias": ("a.post_ln.bias", "f32"),
        "thinker.audio_tower.proj1.weight": ("mm.a.mlp.1.weight", "raw"),
        "thinker.audio_tower.proj1.bias": ("mm.a.mlp.1.bias", "f32"),
        "thinker.audio_tower.proj2.weight": ("mm.a.mlp.2.weight", "raw"),
        "thinker.audio_tower.proj2.bias": ("mm.a.mlp.2.bias", "f32"),
    }
    if src_name in simple:
        return simple[src_name]
    m = re.match(r"^thinker\.audio_tower\.layers\.(\d+)\.(.+)$", src_name)
    if not m:
        return None
    i, rest = m.group(1), m.group(2)
    table = {
        "self_attn.q_proj.weight": (f"a.blk.{i}.attn_q.weight", "raw"),
        "self_attn.q_proj.bias": (f"a.blk.{i}.attn_q.bias", "f32"),
        "self_attn.k_proj.weight": (f"a.blk.{i}.attn_k.weight", "raw"),
        "self_attn.k_proj.bias": (f"a.blk.{i}.attn_k.bias", "f32"),
        "self_attn.v_proj.weight": (f"a.blk.{i}.attn_v.weight", "raw"),
        "self_attn.v_proj.bias": (f"a.blk.{i}.attn_v.bias", "f32"),
        "self_attn.out_proj.weight": (f"a.blk.{i}.attn_out.weight", "raw"),
        "self_attn.out_proj.bias": (f"a.blk.{i}.attn_out.bias", "f32"),
        "self_attn_layer_norm.weight": (f"a.blk.{i}.ln1.weight", "f32"),
        "self_attn_layer_norm.bias": (f"a.blk.{i}.ln1.bias", "f32"),
        "final_layer_norm.weight": (f"a.blk.{i}.ln2.weight", "f32"),
        "final_layer_norm.bias": (f"a.blk.{i}.ln2.bias", "f32"),
        "fc1.weight": (f"a.blk.{i}.ffn_up.weight", "raw"),
        "fc1.bias": (f"a.blk.{i}.ffn_up.bias", "f32"),
        "fc2.weight": (f"a.blk.{i}.ffn_down.weight", "raw"),
        "fc2.bias": (f"a.blk.{i}.ffn_down.bias", "f32"),
    }
    return table.get(rest)


def build_tokenizer_arrays(embedded: dict[str, bytes], vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    vocab = json.loads(embedded["vocab.json"].decode("utf-8"))
    added = json.loads(embedded["added_tokens.json"].decode("utf-8")) if "added_tokens.json" in embedded else {}
    tok_cfg = json.loads(embedded["tokenizer_config.json"].decode("utf-8")) if "tokenizer_config.json" in embedded else {}
    added_decoder = tok_cfg.get("added_tokens_decoder", {})

    id_to_tok: dict[int, str] = {}
    special_ids: set[int] = set()
    for tok, idx in vocab.items():
        id_to_tok[int(idx)] = tok
    for tok, idx in added.items():
        id_to_tok[int(idx)] = tok
        special_ids.add(int(idx))
    for k, meta in added_decoder.items():
        idx = int(k)
        if "content" in meta:
            id_to_tok[idx] = meta["content"]
        if meta.get("special", False):
            special_ids.add(idx)

    tokens: list[str] = []
    ttypes: list[int] = []
    for i in range(vocab_size):
        if i in id_to_tok:
            tokens.append(id_to_tok[i])
            ttypes.append(gguf.TokenType.CONTROL if i in special_ids else gguf.TokenType.NORMAL)
        else:
            tokens.append(f"[PAD{i}]")
            ttypes.append(gguf.TokenType.UNUSED)

    merges_raw = embedded["merges.txt"].decode("utf-8").splitlines()
    merges = [ln for ln in merges_raw if ln and not ln.startswith("#version")]
    return tokens, ttypes, merges


def export_pair(inp: Path, out_lm: Path, out_mmproj: Path, quant_label: str) -> None:
    t0 = time.monotonic()
    with inp.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            embedded, tensors, data_start = read_audiocpp_gguf(mm)
            cfg = json.loads(embedded["config.json"].decode("utf-8"))
            thinker = cfg["thinker_config"]
            tcfg = thinker["text_config"]
            acfg = thinker["audio_config"]

            is_06b = int(tcfg["hidden_size"]) <= 1024
            size_label = "0.6B" if is_06b else "1.7B"
            model_name = f"Confucius4-R2T2-{size_label}-{quant_label}"
            base_name = "Qwen3-ASR-0.6B" if is_06b else "Qwen3-ASR-1.7B"
            base_url = f"https://huggingface.co/Qwen/{base_name}"
            vocab_size = int(tcfg["vocab_size"])

            # --- 1. Write LM GGUF (qwen3vl) ---
            out_lm.parent.mkdir(parents=True, exist_ok=True)
            w_lm = gguf.GGUFWriter(str(out_lm), arch="qwen3vl")
            w_lm.add_type(gguf.GGUFType.MODEL)
            w_lm.add_name(model_name)
            w_lm.add_string("general.size_label", size_label)
            w_lm.add_string("general.license", "other")
            w_lm.add_string("general.license.name", "netease-youdao-model-use-license-agreement")
            w_lm.add_string("general.license.link", "https://raw.githubusercontent.com/netease-youdao/Confucius4-R2T2/refs/heads/master/MODEL_LICENSE")
            w_lm.add_uint32("general.base_model.count", 1)
            w_lm.add_string("general.base_model.0.name", base_name)
            w_lm.add_string("general.base_model.0.organization", "Qwen")
            w_lm.add_string("general.base_model.0.repo_url", base_url)
            w_lm.add_uint32("general.quantization_version", 2)

            head_dim = int(tcfg.get("head_dim", tcfg["hidden_size"] // tcfg["num_attention_heads"]))
            rope_sec = list(tcfg.get("rope_scaling", {}).get("mrope_section", [24, 20, 20]))
            while len(rope_sec) < 4:
                rope_sec.append(0)

            w_lm.add_uint32("qwen3vl.block_count", int(tcfg["num_hidden_layers"]))
            w_lm.add_uint32("qwen3vl.context_length", int(tcfg.get("max_position_embeddings", 65536)))
            w_lm.add_uint32("qwen3vl.embedding_length", int(tcfg["hidden_size"]))
            w_lm.add_uint32("qwen3vl.feed_forward_length", int(tcfg["intermediate_size"]))
            w_lm.add_uint32("qwen3vl.attention.head_count", int(tcfg["num_attention_heads"]))
            w_lm.add_uint32("qwen3vl.attention.head_count_kv", int(tcfg["num_key_value_heads"]))
            w_lm.add_array("qwen3vl.rope.dimension_sections", [int(x) for x in rope_sec[:4]])
            w_lm.add_float32("qwen3vl.rope.freq_base", float(tcfg.get("rope_theta", 1000000.0)))
            w_lm.add_float32("qwen3vl.attention.layer_norm_rms_epsilon", float(tcfg.get("rms_norm_eps", 1e-6)))
            w_lm.add_uint32("qwen3vl.attention.key_length", head_dim)
            w_lm.add_uint32("qwen3vl.attention.value_length", head_dim)
            w_lm.add_uint32("qwen3vl.n_deepstack_layers", 0)

            tokens, ttypes, merges = build_tokenizer_arrays(embedded, vocab_size)
            w_lm.add_tokenizer_model("gpt2")
            w_lm.add_tokenizer_pre("qwen2")
            w_lm.add_token_list(tokens)
            w_lm.add_token_types(ttypes)
            w_lm.add_token_merges(merges)
            w_lm.add_eos_token_id(151645)
            w_lm.add_bos_token_id(151645)
            w_lm.add_pad_token_id(151643)
            w_lm.add_add_bos_token(False)
            w_lm.add_chat_template(R2T2_CHAT_TEMPLATE)

            lm_count = 0
            for t in tensors:
                m = map_lm_name(t.name)
                if m is None:
                    continue
                dst, force_f32 = m
                add_tensor_fast(w_lm, dst, mm, data_start, t, force_f32=force_f32)
                lm_count += 1

            w_lm.write_header_to_file()
            w_lm.write_kv_data_to_file()
            w_lm.write_tensors_to_file()
            w_lm.close()

            # --- 2. Write Audio Encoder mmproj GGUF (clip / qwen3a) ---
            out_mmproj.parent.mkdir(parents=True, exist_ok=True)
            w_mm = gguf.GGUFWriter(str(out_mmproj), arch="clip")
            w_mm.add_type(gguf.GGUFType.MMPROJ)
            w_mm.add_name(f"mmproj-{model_name}")
            w_mm.add_string("general.license", "other")
            w_mm.add_string("general.license.name", "netease-youdao-model-use-license-agreement")
            w_mm.add_string("general.license.link", "https://raw.githubusercontent.com/netease-youdao/Confucius4-R2T2/refs/heads/master/MODEL_LICENSE")
            w_mm.add_uint32("general.quantization_version", 2)

            d_model = int(acfg["d_model"])
            max_pos = int(acfg.get("max_source_positions", 1500))
            w_mm.add_bool("clip.has_audio_encoder", True)
            w_mm.add_string("clip.audio.projector_type", "qwen3a")
            w_mm.add_uint32("clip.audio.projection_dim", int(acfg["output_dim"]))
            w_mm.add_uint32("clip.audio.embedding_length", d_model)
            w_mm.add_uint32("clip.audio.feed_forward_length", int(acfg["encoder_ffn_dim"]))
            w_mm.add_uint32("clip.audio.block_count", int(acfg["encoder_layers"]))
            w_mm.add_uint32("clip.audio.attention.head_count", int(acfg["encoder_attention_heads"]))
            w_mm.add_uint32("clip.audio.num_mel_bins", int(acfg.get("num_mel_bins", 128)))
            w_mm.add_float32("clip.audio.attention.layer_norm_epsilon", 1e-5)

            pos_emb = make_sinusoidal_pos_emb(max_pos, d_model)
            w_mm.add_tensor("a.position_embd.weight", pos_emb, raw_dtype=gguf.GGMLQuantizationType.F32)

            mm_count = 1
            for t in tensors:
                m = map_mmproj_name(t.name)
                if m is None:
                    continue
                dst, mode = m
                if mode == "f32":
                    add_tensor_fast(w_mm, dst, mm, data_start, t, force_f32=True)
                elif mode == "f16":
                    add_tensor_fast(w_mm, dst, mm, data_start, t, force_f16=True)
                elif mode == "conv_bias":
                    c = int(t.dims[0])
                    add_tensor_fast(w_mm, dst, mm, data_start, t, force_f32=True, reshape_f32=(c, 1, 1))
                else:
                    add_tensor_fast(w_mm, dst, mm, data_start, t)
                mm_count += 1

            w_mm.write_header_to_file()
            w_mm.write_kv_data_to_file()
            w_mm.write_tensors_to_file()
            w_mm.close()
        finally:
            mm.close()

    print(
        f"[OK {time.monotonic()-t0:.1f}s] {inp.name} -> "
        f"LM={out_lm.name} ({lm_count}t, {out_lm.stat().st_size/1e6:.2f} MB) + "
        f"mmproj={out_mmproj.name} ({mm_count}t, {out_mmproj.stat().st_size/1e6:.2f} MB)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-lm", type=Path, required=True)
    ap.add_argument("--out-mmproj", type=Path, required=True)
    ap.add_argument("--quant-label", default="Q4_K_M")
    args = ap.parse_args()
    export_pair(args.input, args.out_lm, args.out_mmproj, args.quant_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
