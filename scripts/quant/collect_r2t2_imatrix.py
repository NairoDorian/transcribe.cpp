#!/usr/bin/env python3
"""Collect a multilingual speech importance matrix (TIMX v1) for Confucius4-R2T2
(1.7B or 0.6B) using PyTorch BF16 forward hooks on real speech clips.

Usage:
    uv run --project scripts/envs/qwen3_asr scripts/quant/collect_r2t2_imatrix.py \\
        --model C:/Users/Z/.cache/huggingface/hub/models--netease-youdao--Confucius4-R2T2-0.6B/snapshots/... \\
        --out build/r2t2-imatrix/r2t2-0.6b.timx \\
        --stats-out build/r2t2-imatrix/r2t2-0.6b-activation-stats.json \\
        --parity-out build/r2t2-imatrix/r2t2-0.6b-parity.json
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")


TRACKED_CALIB_CLIPS = [
    "samples/jfk.wav",
    "samples/german.wav",
    "samples/zh.wav",
    "samples/zh-short.wav",
    "samples/zh-long.wav",
    "samples/ja.wav",
    "samples/ja-short.wav",
    "samples/ko.wav",
    "samples/ko-short.wav",
    "samples/ru.wav",
    "samples/ar-short.wav",
    "samples/vi-short.wav",
    "samples/yue.wav",
    "samples/fleurs-de.wav",
    "samples/fleurs-en.wav",
    "samples/fleurs-es.wav",
    "samples/fleurs-fr.wav",
    "samples/fleurs-id.wav",
    "samples/fleurs-ja.wav",
    "samples/fleurs-ru.wav",
    "samples/fleurs-zh.wav",
]

PARITY_CLIPS = [
    "samples/jfk.wav",
    "samples/german.wav",
    "samples/zh.wav",
    "samples/fleurs-fr.wav",
    "samples/fleurs-ru.wav",
    "samples/fleurs-de.wav",
    "samples/fleurs-en.wav",
]

FLEURS_MANIFESTS = [
    "samples/wer/fleurs-en.manifest.jsonl",
    "samples/wer/fleurs-de.manifest.jsonl",
    "samples/wer/fleurs-fr.manifest.jsonl",
    "samples/wer/fleurs-es.manifest.jsonl",
    "samples/wer/fleurs-it.manifest.jsonl",
    "samples/wer/fleurs-ru.manifest.jsonl",
]


def load_wav_16k(path: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        n_out = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def gather_calibration_clips(repo: Path, tail_per_lang: int) -> list[dict]:
    clips: list[dict] = []
    seen: set[str] = set()
    for rel in TRACKED_CALIB_CLIPS:
        p = (repo / rel).resolve()
        if p.exists() and str(p) not in seen:
            seen.add(str(p))
            clips.append({"audio": str(p), "source": rel, "ref_text": ""})
    for rel in FLEURS_MANIFESTS:
        mp = repo / rel
        if not mp.exists():
            continue
        entries = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Take from the TAIL of each manifest so calibration is 100% disjoint
        # from the first 64 dev clips.
        tail = entries[-tail_per_lang:] if len(entries) > 64 + tail_per_lang else entries[64:]
        for e in tail:
            ap = Path(e["audio"])
            if ap.exists() and str(ap) not in seen:
                seen.add(str(ap))
                clips.append({
                    "audio": str(ap),
                    "source": f"{mp.stem}:tail:{e.get('id', '')}",
                    "ref_text": e.get("ref_text", ""),
                    "language": e.get("language", ""),
                })
    return clips


def build_prompt(processor) -> str:
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def write_timx(path: Path, imatrix: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"TIMX")
        f.write(struct.pack("<II", 1, len(imatrix)))
        for name in sorted(imatrix.keys()):
            arr = np.ascontiguousarray(imatrix[name], dtype=np.float32)
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", arr.size))
            f.write(arr.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local snapshot dir or HF repo id")
    ap.add_argument("--out", required=True, type=Path, help="Output .timx path")
    ap.add_argument("--stats-out", type=Path, default=None, help="Output activation stats JSON")
    ap.add_argument("--parity-out", type=Path, default=None, help="Output PyTorch BF16 parity transcripts JSON")
    ap.add_argument("--tail-per-lang", type=int, default=12, help="Tail FLEURS clips per language")
    ap.add_argument("--max-new-tokens", type=int, default=64, help="Decode tokens per clip")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[2]
    t0 = time.monotonic()

    import qwen_asr.inference.qwen3_asr  # noqa: F401
    from transformers import AutoConfig, AutoModel, AutoProcessor

    model_path = Path(args.model)
    local_only = model_path.is_dir()
    print(f"Loading model from {args.model} on {args.device} (bf16)...")
    config = AutoConfig.from_pretrained(str(args.model), trust_remote_code=False, local_files_only=local_only)
    processor = AutoProcessor.from_pretrained(
        str(args.model), trust_remote_code=False, local_files_only=local_only, fix_mistral_regex=True
    )
    model = AutoModel.from_pretrained(
        str(args.model),
        config=config,
        trust_remote_code=False,
        local_files_only=local_only,
        dtype=torch.bfloat16,
    ).eval().to(args.device)

    # Accumulators: tensor_weight_name -> (sum_sq float64 [in_dim], max_abs float64 [in_dim], count int)
    sum_sq: dict[str, np.ndarray] = {}
    max_abs: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    hooks = []

    def record(weight_name: str, x: torch.Tensor) -> None:
        if x is None or not isinstance(x, torch.Tensor):
            return
        with torch.no_grad():
            xf = x.detach().reshape(-1, x.shape[-1]).to(dtype=torch.float32)
            if xf.numel() == 0:
                return
            sq = (xf * xf).sum(dim=0).to("cpu", dtype=torch.float64).numpy()
            ma = xf.abs().amax(dim=0).to("cpu", dtype=torch.float64).numpy()
            n = int(xf.shape[0])
            if weight_name not in sum_sq:
                sum_sq[weight_name] = sq
                max_abs[weight_name] = ma
                counts[weight_name] = n
            else:
                sum_sq[weight_name] += sq
                np.maximum(max_abs[weight_name], ma, out=max_abs[weight_name])
                counts[weight_name] += n

    n_linear = 0
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            wname = f"{mod_name}.weight"
            # Skip untied lm_head alias if present; record under embed_tokens below
            if mod_name.endswith("lm_head"):
                continue
            def _make_pre(wn: str):
                def _pre(_m, inp):
                    if inp and isinstance(inp[0], torch.Tensor):
                        record(wn, inp[0])
                return _pre
            hooks.append(mod.register_forward_pre_hook(_make_pre(wname)))
            n_linear += 1
        elif mod_name == "thinker.model.norm":
            def _norm_hook(_m, _inp, out):
                if isinstance(out, torch.Tensor):
                    record("thinker.model.embed_tokens.weight", out)
            hooks.append(mod.register_forward_hook(_norm_hook))

    print(f"Registered hooks on {n_linear} nn.Linear modules + thinker.model.norm -> embed_tokens")

    clips = gather_calibration_clips(repo, args.tail_per_lang)
    print(f"Calibration set: {len(clips)} clips (tracked + FLEURS tails)")

    prompt = build_prompt(processor)
    parity_set = {str((repo / rel).resolve()): rel for rel in PARITY_CLIPS}
    parity_results: dict[str, dict] = {}

    LANG_NAME = {
        "en": "English", "de": "German", "fr": "French", "es": "Spanish",
        "it": "Italian", "ru": "Russian", "zh": "Chinese", "ja": "Japanese",
        "ko": "Korean", "ar": "Arabic", "vi": "Vietnamese", "yue": "Cantonese",
    }

    for idx, clip in enumerate(clips):
        wav = load_wav_16k(Path(clip["audio"]))
        # Cap ultra-long clips at 30s for clean VRAM usage
        if len(wav) > 30 * 16000:
            wav = wav[: 30 * 16000]

        is_parity = clip["audio"] in parity_set
        ref_text = clip.get("ref_text", "").strip()
        lang_code = clip.get("language", "").strip().lower()

        if is_parity:
            inputs = processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
            inputs = {k: (v.to(args.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            if "input_features" in inputs:
                inputs["input_features"] = inputs["input_features"].to(dtype=torch.bfloat16)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=151645,
                )
            prompt_len = inputs["input_ids"].shape[1]
            seqs = out_ids.sequences if hasattr(out_ids, "sequences") else out_ids
            gen_ids = seqs[0, prompt_len:]
            decoded = processor.batch_decode([gen_ids], skip_special_tokens=True)[0]
            parity_results[parity_set[clip["audio"]]] = {
                "audio": parity_set[clip["audio"]],
                "raw_output": decoded,
                "n_gen_tokens": int(gen_ids.numel()),
            }
        else:
            # Fast single-pass teacher-forced forward (audio encoder + full LM prefill over audio+transcript)
            lang_label = LANG_NAME.get(lang_code, "")
            if ref_text:
                full_text = prompt + (f"language {lang_label}<asr_text>{ref_text}" if lang_label else f"<asr_text>{ref_text}")
            else:
                full_text = prompt
            inputs = processor(text=[full_text], audio=[wav], return_tensors="pt", padding=True)
            inputs = {k: (v.to(args.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            if "input_features" in inputs:
                inputs["input_features"] = inputs["input_features"].to(dtype=torch.bfloat16)
            with torch.no_grad():
                _ = model.thinker(**inputs)
            decoded = f"[tf:{lang_code or 'raw'}] {(ref_text or clip['source'])[:60]}"

        if (idx + 1) % 16 == 0 or idx == 0 or (idx + 1) == len(clips):
            el = time.monotonic() - t0
            print(f"  [{idx+1:3d}/{len(clips)}] {el:6.1f}s | {clip['source']} -> {decoded[:80]}", flush=True)

    for h in hooks:
        h.remove()

    # Build final TIMX float32 importance arrays + stats
    imatrix: dict[str, np.ndarray] = {}
    stats_rows: list[dict] = []
    for wname, sq in sorted(sum_sq.items()):
        cnt = max(counts[wname], 1)
        mean_sq = sq / float(cnt)
        # Guard zeros / NaNs
        mean_sq = np.where(np.isfinite(mean_sq) & (mean_sq > 0.0), mean_sq, 1e-8)
        imatrix[wname] = mean_sq.astype(np.float32)

        rms = np.sqrt(mean_sq)
        mean_rms = float(np.mean(rms))
        max_rms = float(np.max(rms))
        p99_rms = float(np.percentile(rms, 99))
        peak_abs = float(np.max(max_abs[wname]))
        stats_rows.append({
            "tensor": wname,
            "n_cols": int(sq.size),
            "n_tokens": cnt,
            "mean_rms": round(mean_rms, 6),
            "max_rms": round(max_rms, 6),
            "rms_outlier_ratio": round(max_rms / max(mean_rms, 1e-12), 3),
            "p99_rms_ratio": round(p99_rms / max(mean_rms, 1e-12), 3),
            "peak_abs": round(peak_abs, 4),
            "peak_to_rms": round(peak_abs / max(mean_rms, 1e-12), 3),
        })

    write_timx(args.out, imatrix)
    print(f"\nWrote TIMX imatrix ({len(imatrix)} tensors, {args.out.stat().st_size / 1e6:.2f} MB) -> {args.out}")

    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        # Print top 15 down_proj outlier layers for quick visibility
        down_rows = sorted(
            [r for r in stats_rows if "down_proj" in r["tensor"]],
            key=lambda r: r["rms_outlier_ratio"],
            reverse=True,
        )
        print("\nTop 10 down_proj layers by activation RMS outlier ratio (max_rms / mean_rms):")
        for r in down_rows[:10]:
            print(f"  {r['tensor']:50s} ratio={r['rms_outlier_ratio']:7.2f}  peak_abs={r['peak_abs']:8.2f}")
        payload = {
            "model": str(args.model),
            "n_clips": len(clips),
            "calibration_sources": [c["source"] for c in clips],
            "n_tensors": len(stats_rows),
            "tensors": stats_rows,
        }
        args.stats_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote stats -> {args.stats_out}")

    if args.parity_out:
        args.parity_out.parent.mkdir(parents=True, exist_ok=True)
        args.parity_out.write_text(json.dumps(parity_results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote PyTorch BF16 parity transcripts ({len(parity_results)} clips) -> {args.parity_out}")

    print(f"Total elapsed: {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
