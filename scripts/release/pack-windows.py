#!/usr/bin/env python3
"""Pack a finished Windows build into the fork's release archive.

    python scripts/release/pack-windows.py C:/bv --release 0.6.0-fork.2

The build must be the distributable shape (see "A release of this fork" in
docs/fork/README.md):

    cmake --preset wheel-windows-cpu-vulkan -B C:/bv
    cmake --preset wheel-windows-cpu-vulkan -B C:/bc -DTRANSCRIBE_CUDA=ON

Writes <out>/transcribe-native-<release>-<tuple>.tar.gz and its .sha256, where
<tuple> is windows-x86_64-cuda when the build has CUDA, else
windows-x86_64-cpu-vulkan. The layout is upstream's (extract_native_bundle.py):

    transcribe-native-<tuple>/
        transcribe.dll, ggml*.dll     flat, so the backend modules are found
        contract.json                 version, header_hash, backends, lane
        licenses/                     the paths the wheels use

plus, for Rust programs that link it with TRANSCRIBE_DIR=<that folder>:

        lib/transcribe.lib, lib/transcribe-link.json

The CUDA runtime (cudart64, cublas64, cublasLt64) is not in the archive.

Stdlib only; compiles nothing.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# What makes a build run on every x86-64 processor, and leaves out test hooks.
WANTED = {
    "CMAKE_BUILD_TYPE": "Release",
    "TRANSCRIBE_BUILD_SHARED": "ON",
    "TRANSCRIBE_GGML_BACKEND_DL": "ON",
    "TRANSCRIBE_VULKAN": "ON",
    "TRANSCRIBE_USE_OPENMP": "OFF",
    "TRANSCRIBE_ENABLE_VALIDATION_HOOKS": "OFF",
    "TRANSCRIBE_MODEL_SET": "full",
    "GGML_CPU_ALL_VARIANTS": "ON",
    "GGML_NATIVE": "OFF",
}

# Fetched while building and linked into a backend module: their texts are only
# in the build folder. ggml-vulkan compiles its shaders with Shaderc.
FETCHED = {
    "vulkan": ["vk-shaderc/_deps/shaderc-src", "vk-shaderc/_deps/glslang-src",
               "vk-shaderc/_deps/spirv-tools-src", "vk-shaderc/_deps/spirv-headers-src"],
    "cuda": ["_deps/cccl-src"],
}

# The sources whose change makes a build stale.
COMPILED = ["src", "include", "ggml", "cmake", "CMakeLists.txt"]


def fail(msg: str):
    raise SystemExit(f"error: {msg}")


def check_cache(build: Path) -> None:
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        fail(f"{build} is not a CMake build folder")
    text = cache.read_text(encoding="utf-8", errors="replace")
    has = dict(re.findall(r"^([A-Za-z0-9_]+):[A-Z]+=(.*)$", text, re.M))
    wrong = [f"{k}={has.get(k)} (wanted {v})" for k, v in WANTED.items() if has.get(k) != v]
    if wrong:
        fail("this build is not for other computers: " + ", ".join(wrong))


def check_commit(commit: str) -> None:
    diff = subprocess.run(["git", "diff", "--quiet", commit, "--", *COMPILED], cwd=ROOT)
    if diff.returncode != 0:
        fail(f"the sources differ from {commit!r}, which was built: commit, configure and build again")


def collect(prefix: Path, build: Path, lane: str) -> dict[str, bytes]:
    """The archive's files by name, from an installed `prefix` of `build`."""
    link = json.loads((prefix / "lib/transcribe-link.json").read_text(encoding="utf-8"))
    kinds = link["backends"]
    files = {p.name: p.read_bytes() for p in (prefix / "bin").glob("*.dll")}
    # ggml-cpu-x64 is the floor every processor can load.
    wanted = ["transcribe.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll"]
    wanted += [f"ggml-{kind}.dll" for kind in kinds if kind != "cpu"]
    missing = [name for name in wanted if name not in files]
    if missing:
        fail(f"the install has no {', '.join(missing)}")

    contract = {
        "version": link["version"],
        "header_hash": (ROOT / "include/transcribe.abihash").read_text(encoding="utf-8").strip(),
        "backends": kinds,
        "lane": lane,
    }
    files["contract.json"] = (json.dumps(contract, indent=2) + "\n").encode()

    # The DLLs lie at the root here, not in bin/.
    link["module_dir"] = "."
    files["lib/transcribe-link.json"] = (json.dumps(link, indent=2) + "\n").encode()
    files["lib/transcribe.lib"] = (prefix / "lib/transcribe.lib").read_bytes()

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for text in pyproject["project"]["license-files"]:
        files[f"licenses/{text}"] = (ROOT / text).read_bytes()
    for kind in kinds:
        for source in FETCHED.get(kind, []):
            texts = [p for p in (build / source).glob("LICENSE*") if p.is_file()]
            if not texts:
                fail(f"no license text in {build / source}")
            name = Path(source).name.removesuffix("-src")
            for text in texts:
                files[f"licenses/{name}/{text.name}"] = text.read_bytes()
    return files


def write_archive(files: dict[str, bytes], top: str, archive: Path) -> None:
    """Same files, same bytes: sorted, no times, no owner."""
    with (archive.open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as gz,
          tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar):
        for name in sorted(files):
            info = tarfile.TarInfo(f"{top}/{name}")
            # Noodle's reader refuses longer names.
            if len(info.name.encode()) > 100:
                fail(f"name over 100 bytes: {info.name}")
            info.size = len(files[name])
            info.mode = 0o755 if name.endswith(".dll") else 0o644
            tar.addfile(info, io.BytesIO(files[name]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build", type=Path, help="finished build folder")
    ap.add_argument("--release", required=True, help="the fork's release, e.g. 0.6.0-fork.2")
    ap.add_argument("--out", type=Path, default=ROOT / "dist", help="default: dist/")
    args = ap.parse_args()

    build = args.build.resolve()
    check_cache(build)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp)
        subprocess.run(["cmake", "--install", str(build), "--config", "Release", "--prefix", str(prefix)],
                       check=True, stdout=subprocess.DEVNULL)
        link = json.loads((prefix / "lib/transcribe-link.json").read_text(encoding="utf-8"))
        if not re.fullmatch(re.escape(link["version"]) + r"-[0-9a-z][0-9a-z.]*", args.release):
            fail(f"--release must be {link['version']}-<fork's own part>: upstream owns {link['version']}")
        check_commit(link["commit"])
        lane = "cuda" if "cuda" in link["backends"] else "cpu-vulkan"
        files = collect(prefix, build, lane)

    args.out.mkdir(parents=True, exist_ok=True)
    platform = f"windows-x86_64-{lane}"
    archive = args.out / f"transcribe-native-{args.release}-{platform}.tar.gz"
    write_archive(files, f"transcribe-native-{platform}", archive)
    data = archive.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    archive.with_name(archive.name + ".sha256").write_bytes(f"{digest}  {archive.name}\n".encode())

    # Every DLL name the files mention and the archive has not: what the
    # computer must bring. A name may be one that is only tried.
    named = set()
    for name, content in files.items():
        if name.endswith(".dll"):
            named.update(m.decode().lower() for m in re.findall(rb"[A-Za-z0-9_.+-]{2,60}\.dll", content))
    print(f"{archive}\nbuilt from {link['commit']}, backends {', '.join(link['backends'])}, {len(files)} files")
    print("from the computer:", ", ".join(sorted(named - {n.lower() for n in files})))
    print(f"bytes: {len(data):_},\nsha256_hex: \"{digest}\",")
    return 0


if __name__ == "__main__":
    sys.exit(main())
