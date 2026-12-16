#!/usr/bin/env python3
"""Unified Stage A / B / C evaluation harness for Confucius4-R2T2 quantization arms.

Supports:
  - canary : Stage A multilingual canary smoke (15 tracked clips, auto lang-ID, empty/loop check)
  - dev    : Stage B stratified 256-utterance 4-language FLEURS dev sweep (DE/FR/RU/EN, auto mode)
  - full   : Stage C authoritative 6-language full FLEURS (4,797 utterances) + streaming (320/160ms)
  - bench  : Interleaved 4-rep (drop first, mean of 3) speed benchmark on CUDA and/or CPU

Usage:
    uv run scripts/quant/eval_r2t2_arms.py canary --model ... --arm-name M --out reports/quant/...
    uv run scripts/quant/eval_r2t2_arms.py dev    --model ... --arm-name M --out reports/quant/...
    uv run scripts/quant/eval_r2t2_arms.py full   --model ... --arm-name M --out reports/quant/...
    uv run scripts/quant/eval_r2t2_arms.py bench  --models Q8=...,M=... --backend cuda --out ...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CUDA_CLI = REPO / "build/r2t2-cuda/bin/Release/transcribe-cli.exe"
DEFAULT_CPU_CLI = REPO / "build/bin/Release/transcribe-cli.exe"
SCORE_PY = REPO / "scripts/wer/score.py"

CANARY_CLIPS = [
    ("samples/jfk.wav", "en"),
    ("samples/german.wav", "de"),
    ("samples/zh.wav", "zh"),
    ("samples/zh-long.wav", "zh"),
    ("samples/fleurs-en.wav", "en"),
    ("samples/fleurs-de.wav", "de"),
    ("samples/fleurs-fr.wav", "fr"),
    ("samples/fleurs-es.wav", "es"),
    ("samples/fleurs-ru.wav", "ru"),
    ("samples/fleurs-ja.wav", "ja"),
    ("samples/fleurs-zh.wav", "zh"),
    ("samples/ru.wav", "ru"),
    ("samples/ja.wav", "ja"),
    ("samples/ko.wav", "ko"),
    ("samples/ar-short.wav", "ar"),
]

DEV_LANGS = [
    ("de", "samples/wer/fleurs-de.manifest.jsonl", 64),
    ("fr", "samples/wer/fleurs-fr.64.manifest.jsonl", 64),
    ("ru", "samples/wer/fleurs-ru.manifest.jsonl", 64),
    ("en", "samples/wer/fleurs-en.manifest.jsonl", 64),
]

FULL_LANGS = [
    ("en", "samples/wer/fleurs-en.manifest.jsonl"),
    ("de", "samples/wer/fleurs-de.manifest.jsonl"),
    ("fr", "samples/wer/fleurs-fr.manifest.jsonl"),
    ("es", "samples/wer/fleurs-es.manifest.jsonl"),
    ("it", "samples/wer/fleurs-it.manifest.jsonl"),
    ("ru", "samples/wer/fleurs-ru.manifest.jsonl"),
]


EN_STOPWORDS = {
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "this", "it",
    "are", "was", "were", "have", "from", "you", "they", "which", "their", "about",
}


def looks_like_english_switch(hyp: str, expected_lang: str) -> bool:
    if expected_lang == "en" or not hyp.strip():
        return False
    if expected_lang == "ru":
        cyr = sum(1 for c in hyp if "\u0400" <= c <= "\u04ff")
        lat = sum(1 for c in hyp if ("a" <= c.lower() <= "z"))
        return lat >= 12 and cyr < 3
    words = re.findall(r"[a-zA-Z']+", hyp.lower())
    if len(words) < 5:
        return False
    hits = sum(1 for w in words if w in EN_STOPWORDS)
    return hits >= 3 and (hits / len(words)) >= 0.25


def has_repetition_loop(text: str) -> bool:
    words = text.strip().split()
    if len(words) < 18:
        return False
    for n in (1, 2, 3, 4):
        for i in range(len(words) - n * 6):
            pat = words[i : i + n]
            reps = 1
            j = i + n
            while j + n <= len(words) and words[j : j + n] == pat:
                reps += 1
                j += n
            if reps >= 6:
                return True
    return False


def audio_duration_s(path: Path) -> float:
    import struct
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    pos = 12
    byte_rate = 0
    data_size = 0
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csz = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        if cid == b"fmt " and pos + 8 + 16 <= len(data):
            byte_rate = struct.unpack("<I", data[pos + 16 : pos + 20])[0]
        elif cid == b"data":
            data_size = csz
        pos += 8 + csz + (csz & 1)
    return data_size / float(byte_rate) if byte_rate > 0 else 0.0


def run_batch_cli(
    cli: Path,
    model: Path,
    entries: list[dict],
    *,
    backend: str,
    language: str | None = None,
    stream_chunk_ms: int = 0,
    batch_size: int = 1,
    timeout_s: int = 1800,
) -> tuple[int, dict, list[dict], str]:
    """Run transcribe-cli --batch --batch-jsonl and return (rc, header, rows, stderr_tail)."""
    ordered = entries
    if batch_size > 1 and stream_chunk_ms <= 0:
        ordered = sorted(entries, key=lambda e: Path(e["audio"]).stat().st_size if Path(e["audio"]).exists() else 0)
    with tempfile.NamedTemporaryFile("w", suffix=".list", delete=False, encoding="utf-8") as tf:
        batch_list = Path(tf.name)
        for e in ordered:
            tf.write(e["audio"] + "\n")

    cmd = [
        str(cli),
        "-q",
        "-m", str(model),
        "--batch", str(batch_list),
        "--batch-jsonl",
        "--backend", backend,
        "--timestamps", "none",
        "--no-itn",
    ]
    if batch_size > 1 and stream_chunk_ms <= 0:
        cmd += ["--batch-size", str(batch_size)]
    if language:
        cmd += ["--language", language]
    if stream_chunk_ms > 0:
        cmd += ["--stream-chunk-ms", str(stream_chunk_ms)]

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    finally:
        batch_list.unlink(missing_ok=True)
    wall_s = time.monotonic() - t0

    header: dict = {"wall_s": round(wall_s, 3)}
    rows: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") == "batch_header":
            header.update(obj)
        else:
            rows.append(obj)
    err_tail = "\n".join(proc.stderr.splitlines()[-30:])
    return proc.returncode, header, rows, err_tail


def score_entries_from_rows(
    manifest_entries: list[dict],
    cli_rows: list[dict],
    header: dict,
    lang: str,
    *,
    backend: str,
    auto_lang: bool = True,
    stream_chunk_ms: int = 0,
    keep_jsonl_path: Path | None = None,
) -> dict:
    by_audio = {e["audio"]: e for e in manifest_entries}
    by_audio_norm = {os.path.normcase(os.path.normpath(e["audio"])): e for e in manifest_entries}

    out_lines: list[dict] = [
        {
            "type": "batch_header",
            "language": lang,
            "auto_language": auto_lang,
            "backend": backend,
            "stream_chunk_ms": stream_chunk_ms,
            "load_ms": header.get("load_ms", 0.0),
            "wall_s": header.get("wall_s", 0.0),
        }
    ]

    empty_count = 0
    loop_count = 0
    cli_err_count = 0
    lang_en_switch = 0
    total_encode_ms = 0.0
    total_decode_ms = 0.0

    for r in cli_rows:
        ap = r.get("file") or r.get("audio") or ""
        ent = by_audio.get(ap) or by_audio_norm.get(os.path.normcase(os.path.normpath(ap)))
        if ent is None:
            continue
        hyp = r.get("text", "")
        err_msg = r.get("error", "")
        if err_msg:
            cli_err_count += 1
        if not hyp.strip():
            empty_count += 1
        if has_repetition_loop(hyp) or "repetition" in err_msg.lower():
            loop_count += 1
        if looks_like_english_switch(hyp, lang):
            lang_en_switch += 1
        total_encode_ms += float(r.get("encode_ms", 0.0))
        total_decode_ms += float(r.get("decode_ms", 0.0))
        out_lines.append({
            "id": ent["id"],
            "audio": ent["audio"],
            "ref_text": ent["ref_text"],
            "hyp_text": hyp,
            "cli_error": err_msg,
            "mel_ms": r.get("mel_ms", 0.0),
            "encode_ms": r.get("encode_ms", 0.0),
            "decode_ms": r.get("decode_ms", 0.0),
        })

    if keep_jsonl_path is not None:
        keep_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path = keep_jsonl_path
        cleanup = False
    else:
        tf = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        tf.close()
        jsonl_path = Path(tf.name)
        cleanup = True

    score_path = jsonl_path.with_suffix(".score.json")
    try:
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for item in out_lines:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        sr = subprocess.run(
            ["uv", "run", str(SCORE_PY), str(jsonl_path), "--language", lang],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if sr.returncode != 0 or not score_path.exists():
            return {
                "status": "score_error",
                "stderr_tail": sr.stderr[-1000:],
                "n": len(manifest_entries),
            }
        sc = json.loads(score_path.read_text(encoding="utf-8"))
    finally:
        if cleanup:
            jsonl_path.unlink(missing_ok=True)
            score_path.unlink(missing_ok=True)

    return {
        "status": "ok",
        "n": sc.get("n", len(manifest_entries)),
        "metric": sc.get("metric", "wer"),
        "wer_pct": round(float(sc.get("error_rate_pct", sc.get("wer_pct", 0.0))), 3),
        "ci_lo": round(float(sc.get("error_rate_ci_lo", sc.get("wer_ci_lo", 0.0))) * 100.0, 3),
        "ci_hi": round(float(sc.get("error_rate_ci_hi", sc.get("wer_ci_hi", 0.0))) * 100.0, 3),
        "empty": empty_count,
        "loops": loop_count,
        "cli_errors": cli_err_count,
        "lang_en_switch": lang_en_switch,
        "load_ms": round(float(header.get("load_ms", 0.0)), 1),
        "wall_s": header.get("wall_s", 0.0),
        "encode_ms_tot": round(total_encode_ms, 1),
        "decode_ms_tot": round(total_decode_ms, 1),
        "lat_p50_ms": round(float(sc.get("latency_p50_ms", 0.0)), 1),
    }


def score_manifest_run(
    cli: Path,
    model: Path,
    manifest_entries: list[dict],
    lang: str,
    *,
    backend: str,
    auto_lang: bool = True,
    stream_chunk_ms: int = 0,
    batch_size: int = 1,
    keep_jsonl_path: Path | None = None,
) -> dict:
    hint = None if auto_lang else lang
    rc, header, cli_rows, err_tail = run_batch_cli(
        cli, model, manifest_entries, backend=backend, language=hint,
        stream_chunk_ms=stream_chunk_ms, batch_size=batch_size,
    )
    if rc != 0:
        return {
            "status": "cli_error",
            "returncode": rc,
            "stderr_tail": err_tail,
            "n": len(manifest_entries),
        }
    return score_entries_from_rows(
        manifest_entries,
        cli_rows,
        header,
        lang,
        backend=backend,
        auto_lang=auto_lang,
        stream_chunk_ms=stream_chunk_ms,
        keep_jsonl_path=keep_jsonl_path,
    )


def cmd_canary(args: argparse.Namespace) -> int:
    entries = []
    for rel, lang in CANARY_CLIPS:
        p = (REPO / rel).resolve()
        if p.exists():
            entries.append({"id": rel, "audio": str(p), "expected_lang": lang})

    rc, header, rows, err_tail = run_batch_cli(
        args.cli, args.model, entries, backend=args.backend, language=None, stream_chunk_ms=args.stream_chunk_ms
    )
    size_bytes = args.model.stat().st_size if args.model.exists() else 0
    result = {
        "stage": "canary",
        "arm": args.arm_name,
        "model": str(args.model),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1e6, 2),
        "backend": args.backend,
        "stream_chunk_ms": args.stream_chunk_ms,
        "returncode": rc,
        "load_ms": header.get("load_ms", 0.0),
        "wall_s": header.get("wall_s", 0.0),
        "clips": [],
    }
    if rc != 0:
        result["status"] = "load_or_run_failed"
        result["stderr_tail"] = err_tail
        print(f"[FAIL] {args.arm_name} ({result['size_mb']} MB): rc={rc}\n{err_tail}")
    else:
        by_audio = {os.path.normcase(os.path.normpath(e["audio"])): e for e in entries}
        n_empty = 0
        n_loop = 0
        n_lang_ok = 0
        n_lang_tot = 0
        for r in rows:
            ap = r.get("file") or r.get("audio") or ""
            ent = by_audio.get(os.path.normcase(os.path.normpath(ap)), {})
            exp = ent.get("expected_lang", "")
            txt = r.get("text", "")
            empty = not txt.strip()
            loop = has_repetition_loop(txt) or ("repetition" in r.get("error", "").lower())
            en_sw = looks_like_english_switch(txt, exp)
            if empty:
                n_empty += 1
            if loop:
                n_loop += 1
            if not en_sw and not empty:
                n_lang_ok += 1
            n_lang_tot += 1
            result["clips"].append({
                "clip": ent.get("id", ap),
                "expected_lang": exp,
                "en_switch": en_sw,
                "empty": empty,
                "loop": loop,
                "error": r.get("error", ""),
                "text": txt,
            })
        result["status"] = "ok" if (n_empty == 0 and n_loop == 0) else "degraded"
        result["n_empty"] = n_empty
        result["n_loop"] = n_loop
        result["lang_ok"] = n_lang_ok
        result["lang_total"] = n_lang_tot
        print(
            f"[{result['status'].upper()}] {args.arm_name:24s} {result['size_mb']:7.1f} MB | "
            f"empty={n_empty} loops={n_loop} ok={n_lang_ok}/{n_lang_tot} wall={result['wall_s']}s"
        )
        for c in result["clips"]:
            if c["empty"] or c["loop"] or c["en_switch"]:
                print(f"    ! {c['clip']:24s} exp={c['expected_lang']} en_sw={c['en_switch']} txt={c['text'][:70]}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if rc == 0 else 1


def cmd_dev(args: argparse.Namespace) -> int:
    size_bytes = args.model.stat().st_size if args.model.exists() else 0
    per_lang: dict[str, dict] = {}
    wers: list[float] = []
    tot_empty = 0
    tot_loops = 0
    tot_en_sw = 0

    lang_entries = []
    for lang, rel, limit in DEV_LANGS:
        mp = REPO / rel
        entries = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()][:limit]
        lang_entries.append((lang, entries))

    if not args.hint_lang:
        # Single model load for all 256 utterances across 4 languages!
        all_entries = [e for _, ents in lang_entries for e in ents]
        rc, header, cli_rows, err_tail = run_batch_cli(
            args.cli, args.model, all_entries, backend=args.backend, language=None,
            stream_chunk_ms=args.stream_chunk_ms, batch_size=args.batch_size,
        )
        if rc != 0:
            print(f"[FAIL] {args.arm_name}: rc={rc} {err_tail[-300:]}")
            return 1
        for lang, entries in lang_entries:
            res = score_entries_from_rows(
                entries, cli_rows, header, lang, backend=args.backend, auto_lang=True,
                stream_chunk_ms=args.stream_chunk_ms,
            )
            per_lang[lang] = res
            if res.get("status") != "ok":
                print(f"[FAIL] {args.arm_name} on {lang}: {res}")
                break
            wers.append(res["wer_pct"])
            tot_empty += res["empty"]
            tot_loops += res["loops"]
            tot_en_sw += res["lang_en_switch"]
    else:
        for lang, entries in lang_entries:
            res = score_manifest_run(
                args.cli, args.model, entries, lang, backend=args.backend,
                auto_lang=False, stream_chunk_ms=args.stream_chunk_ms,
            )
            per_lang[lang] = res
            if res.get("status") != "ok":
                print(f"[FAIL] {args.arm_name} on {lang}: {res}")
                break
            wers.append(res["wer_pct"])
            tot_empty += res["empty"]
            tot_loops += res["loops"]
            tot_en_sw += res["lang_en_switch"]

    macro = round(sum(wers) / len(wers), 3) if len(wers) == len(DEV_LANGS) else None
    out_obj = {
        "stage": "dev256",
        "arm": args.arm_name,
        "model": str(args.model),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1e6, 2),
        "backend": args.backend,
        "auto_lang": not args.hint_lang,
        "stream_chunk_ms": args.stream_chunk_ms,
        "macro_wer_pct": macro,
        "tot_empty": tot_empty,
        "tot_loops": tot_loops,
        "tot_en_switch": tot_en_sw,
        "per_lang": per_lang,
    }
    if macro is not None:
        parts = " ".join(f"{lg}={per_lang[lg]['wer_pct']:.2f}%" for lg, _, _ in DEV_LANGS)
        print(
            f"[DEV256] {args.arm_name:28s} {out_obj['size_mb']:7.1f} MB | "
            f"macro={macro:5.2f}% ({parts}) | empty={tot_empty} loops={tot_loops} en_sw={tot_en_sw}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if macro is not None else 1


def cmd_eval600(args: argparse.Namespace) -> int:
    """Fast stratified 6-language FLEURS evaluation (first 100 clips x 6 langs = 600 clips, single model load)."""
    size_bytes = args.model.stat().st_size if args.model.exists() else 0
    per_lang: dict[str, dict] = {}
    wers: list[float] = []
    tot_empty = 0
    tot_loops = 0
    tot_en_sw = 0

    lang_entries = []
    for lang, rel in FULL_LANGS:
        mp = REPO / rel
        # Exclude last 12 tail clips (used for imatrix calibration); take first 100 clips deterministically.
        raw = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        entries = raw[:-12][:100]
        lang_entries.append((lang, entries))

    all_entries = [e for _, ents in lang_entries for e in ents]
    rc, header, cli_rows, err_tail = run_batch_cli(
        args.cli, args.model, all_entries, backend=args.backend, language=None,
        stream_chunk_ms=args.stream_chunk_ms, batch_size=args.batch_size,
    )
    if rc != 0:
        print(f"[FAIL] {args.arm_name}: rc={rc} {err_tail[-300:]}")
        return 1

    for lang, entries in lang_entries:
        res = score_entries_from_rows(
            entries, cli_rows, header, lang, backend=args.backend, auto_lang=True,
            stream_chunk_ms=args.stream_chunk_ms,
        )
        per_lang[lang] = res
        if res.get("status") != "ok":
            print(f"[FAIL] {args.arm_name} on {lang}: {res}")
            break
        wers.append(res["wer_pct"])
        tot_empty += res["empty"]
        tot_loops += res["loops"]
        tot_en_sw += res["lang_en_switch"]

    macro = round(sum(wers) / len(wers), 3) if len(wers) == len(FULL_LANGS) else None
    out_obj = {
        "stage": "eval600",
        "arm": args.arm_name,
        "model": str(args.model),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1e6, 2),
        "backend": args.backend,
        "auto_lang": True,
        "stream_chunk_ms": args.stream_chunk_ms,
        "wall_s": header.get("wall_s", 0.0),
        "macro_wer_pct": macro,
        "tot_empty": tot_empty,
        "tot_loops": tot_loops,
        "tot_en_switch": tot_en_sw,
        "per_lang": per_lang,
    }
    if macro is not None:
        parts = " ".join(f"{lg}={per_lang[lg]['wer_pct']:.2f}%" for lg, _ in FULL_LANGS)
        print(
            f"[EVAL600] {args.arm_name:28s} {out_obj['size_mb']:7.1f} MB | "
            f"macro={macro:5.2f}% ({parts}) | emp={tot_empty} lp={tot_loops} sw={tot_en_sw} wall={out_obj['wall_s']}s"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if macro is not None else 1


def cmd_full(args: argparse.Namespace) -> int:
    size_bytes = args.model.stat().st_size if args.model.exists() else 0
    per_lang: dict[str, dict] = {}
    wers: list[float] = []
    for lang, rel in FULL_LANGS:
        mp = REPO / rel
        entries = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        keep_p = (args.out.parent / f"{args.arm_name}.fleurs-{lang}.jsonl") if args.out else None
        res = score_manifest_run(
            args.cli,
            args.model,
            entries,
            lang,
            backend=args.backend,
            auto_lang=not args.hint_lang,
            stream_chunk_ms=args.stream_chunk_ms,
            batch_size=args.batch_size,
            keep_jsonl_path=keep_p,
        )
        per_lang[lang] = res
        if res.get("status") == "ok":
            wers.append(res["wer_pct"])
            print(
                f"  [FULL {args.arm_name}] fleurs-{lang} (N={res['n']}): "
                f"WER={res['wer_pct']:.2f}% [{res['ci_lo']:.2f}, {res['ci_hi']:.2f}] "
                f"empty={res['empty']} loops={res['loops']} en_sw={res['lang_en_switch']} wall={res['wall_s']}s"
            )
        else:
            print(f"  [FAIL {args.arm_name}] fleurs-{lang}: {res}")

    macro = round(sum(wers) / len(wers), 3) if len(wers) == len(FULL_LANGS) else None
    out_obj = {
        "stage": "full_fleurs6",
        "arm": args.arm_name,
        "model": str(args.model),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1e6, 2),
        "backend": args.backend,
        "auto_lang": not args.hint_lang,
        "stream_chunk_ms": args.stream_chunk_ms,
        "macro_wer_pct": macro,
        "per_lang": per_lang,
    }
    if macro is not None:
        print(f"==> [FULL MACRO] {args.arm_name} ({out_obj['size_mb']} MB): {macro:.2f}%")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if macro is not None else 1


def cmd_bench(args: argparse.Namespace) -> int:
    # Interleaved 4-rep (drop first, average 3) timing bench across multiple models.
    specs = []
    for s in args.models.split(","):
        tag, path = s.split("=", 1)
        specs.append((tag.strip(), Path(path.strip())))

    clip_paths = [(REPO / rel).resolve() for rel in args.clips.split(",")]
    total_audio_s = sum(audio_duration_s(p) for p in clip_paths)
    entries = [{"id": p.name, "audio": str(p)} for p in clip_paths]

    timings: dict[str, list[dict]] = {tag: [] for tag, _ in specs}
    for rep in range(args.reps):
        for tag, mpath in specs:
            rc, hdr, rows, err = run_batch_cli(args.cli, mpath, entries, backend=args.backend)
            if rc != 0:
                print(f"[BENCH FAIL] {tag} rep {rep}: rc={rc}\n{err}")
                return 1
            enc_ms = sum(float(r.get("encode_ms", 0.0)) for r in rows)
            dec_ms = sum(float(r.get("decode_ms", 0.0)) for r in rows)
            mel_ms = sum(float(r.get("mel_ms", 0.0)) for r in rows)
            tot_ms = mel_ms + enc_ms + dec_ms
            timings[tag].append({
                "rep": rep,
                "load_ms": float(hdr.get("load_ms", 0.0)),
                "mel_ms": mel_ms,
                "encode_ms": enc_ms,
                "decode_ms": dec_ms,
                "infer_ms": tot_ms,
                "rtfx": (total_audio_s * 1000.0 / tot_ms) if tot_ms > 0 else 0.0,
            })

    summary = []
    for tag, mpath in specs:
        kept = timings[tag][1:] if len(timings[tag]) > 1 else timings[tag]
        mean_enc = sum(x["encode_ms"] for x in kept) / len(kept)
        mean_dec = sum(x["decode_ms"] for x in kept) / len(kept)
        mean_inf = sum(x["infer_ms"] for x in kept) / len(kept)
        mean_load = sum(x["load_ms"] for x in kept) / len(kept)
        rtfx = (total_audio_s * 1000.0 / mean_inf) if mean_inf > 0 else 0.0
        row = {
            "arm": tag,
            "size_mb": round(mpath.stat().st_size / 1e6, 2),
            "backend": args.backend,
            "audio_s": round(total_audio_s, 3),
            "load_ms": round(mean_load, 1),
            "encode_ms": round(mean_enc, 1),
            "decode_ms": round(mean_dec, 1),
            "infer_ms": round(mean_inf, 1),
            "rtfx": round(rtfx, 2),
            "reps": timings[tag],
        }
        summary.append(row)

    base_inf = summary[0]["infer_ms"]
    print(f"\nInterleaved bench ({args.backend}, {args.reps} reps drop-1st, audio={total_audio_s:.2f}s):")
    print(f"{'arm':24s} {'MB':>7s} {'load':>7s} {'enc':>7s} {'dec':>7s} {'infer':>7s} {'RTFx':>7s} {'vs_base':>8s}")
    print("-" * 82)
    for r in summary:
        spd = ((base_inf / r["infer_ms"]) - 1.0) * 100.0 if r["infer_ms"] > 0 else 0.0
        r["vs_base_pct"] = round(spd, 1)
        print(
            f"{r['arm']:24s} {r['size_mb']:7.1f} {r['load_ms']:7.1f} {r['encode_ms']:7.1f} "
            f"{r['decode_ms']:7.1f} {r['infer_ms']:7.1f} {r['rtfx']:7.1f}x {spd:+7.1f}%"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("canary", "dev", "eval600", "full"):
        sp = sub.add_parser(name)
        sp.add_argument("--model", type=Path, required=True)
        sp.add_argument("--arm-name", required=True)
        sp.add_argument("--cli", type=Path, default=DEFAULT_CUDA_CLI)
        sp.add_argument("--backend", default="cuda")
        sp.add_argument("--stream-chunk-ms", type=int, default=0)
        sp.add_argument("--batch-size", type=int, default=1)
        sp.add_argument("--hint-lang", action="store_true", help="Pass --language hint instead of auto mode")
        sp.add_argument("--out", type=Path, default=None)

    bp = sub.add_parser("bench")
    bp.add_argument("--models", required=True, help="Comma-separated TAG=PATH pairs (first = baseline)")
    bp.add_argument("--clips", default="samples/german.wav,samples/jfk.wav,samples/zh.wav")
    bp.add_argument("--cli", type=Path, default=DEFAULT_CUDA_CLI)
    bp.add_argument("--backend", default="cuda")
    bp.add_argument("--reps", type=int, default=4)
    bp.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "canary":
        return cmd_canary(args)
    if args.cmd == "dev":
        return cmd_dev(args)
    if args.cmd == "eval600":
        return cmd_eval600(args)
    if args.cmd == "full":
        return cmd_full(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
