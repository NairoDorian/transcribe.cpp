#!/usr/bin/env python3
"""pack-windows.py on a made-up install: python scripts/release/test_pack_windows.py"""

import importlib.util
import json
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pack_windows", HERE / "pack-windows.py")
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


def refuses(call) -> bool:
    try:
        call()
    except SystemExit:
        return True
    return False


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        prefix, build = Path(tmp) / "prefix", Path(tmp) / "build"
        dlls = ["transcribe", "ggml", "ggml-base", "ggml-cpu-x64", "ggml-cpu-haswell", "ggml-vulkan"]
        (prefix / "bin").mkdir(parents=True)
        (prefix / "lib").mkdir()
        for name in dlls:
            (prefix / "bin" / f"{name}.dll").write_bytes(name.encode())
        (prefix / "lib/transcribe.lib").write_bytes(b"lib")
        link = {"version": "0.6.0", "commit": "0", "module_dir": "bin", "backends": ["vulkan", "cpu"]}
        (prefix / "lib/transcribe-link.json").write_text(json.dumps(link), encoding="utf-8")
        assert refuses(lambda: pack.collect(prefix, build, "cpu-vulkan")), "Shaderc's texts are missing"
        for source in pack.FETCHED["vulkan"]:
            (build / source).mkdir(parents=True)
            (build / source / "LICENSE").write_text("text", encoding="utf-8")

        files = pack.collect(prefix, build, "cpu-vulkan")
        top = "transcribe-native-windows-x86_64-cpu-vulkan"
        one, two = Path(tmp) / "one.tar.gz", Path(tmp) / "two.tar.gz"
        pack.write_archive(files, top, one)
        pack.write_archive(files, top, two)
        assert one.read_bytes() == two.read_bytes(), "the same files give the same bytes"
        with tarfile.open(one) as tar:
            names = set(tar.getnames())
            contract = json.load(tar.extractfile(f"{top}/contract.json"))
            manifest = json.load(tar.extractfile(f"{top}/lib/transcribe-link.json"))
        assert {f"{top}/{name}.dll" for name in dlls} <= names
        assert {f"{top}/licenses/LICENSE", f"{top}/licenses/ggml/LICENSE",
                f"{top}/licenses/licenses/tinyasr-Apache-2.0.txt", f"{top}/licenses/glslang/LICENSE"} <= names
        assert list(contract) == ["version", "header_hash", "backends", "lane"] and contract["lane"] == "cpu-vulkan"
        assert manifest["module_dir"] == "."

        (prefix / "bin/ggml-cpu-x64.dll").unlink()
        assert refuses(lambda: pack.collect(prefix, build, "cpu-vulkan")), "no floor for old processors"

        cache = "\n".join(f"{k}:STRING={v}" for k, v in pack.WANTED.items())
        (build / "CMakeCache.txt").write_text(cache, encoding="utf-8")
        pack.check_cache(build)
        (build / "CMakeCache.txt").write_text(cache.replace("GGML_NATIVE:STRING=OFF", "GGML_NATIVE:BOOL=ON"),
                                              encoding="utf-8")
        assert refuses(lambda: pack.check_cache(build)), "tuned to this computer"
    print("ok")


if __name__ == "__main__":
    main()
