"""Generate the inferna._native type stubs with nanobind's stubgen.

    python scripts/gen_stubs.py           write src/inferna/_native/*.pyi
    python scripts/gen_stubs.py --check   fail when the checked-in stubs differ

Run against an installed build with whisper and sd enabled.
"""

import argparse
import difflib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "src" / "inferna" / "_native"


def generate(out: Path) -> dict[str, str]:
    subprocess.run(
        [sys.executable, "-m", "nanobind.stubgen", "-m", "inferna._native", "-r", "-P", "-q", "-O", str(out)],
        check=True,
    )
    # stubgen names the package directory after the extension file
    (pkg,) = [p for p in out.iterdir() if p.is_dir()]
    return {p.name: _buffers(p.read_text()) for p in sorted(pkg.glob("*.pyi"))}


# nanobind renders an nb::ndarray parameter as a numpy NDArray. The bindings
# take any buffer (array.array, memoryview, numpy), and numpy is optional.
_NDARRAY = re.compile(r"Annotated\[NDArray\[numpy\.\w+\], dict\((?:[^()]|\([^()]*\))*\)\]|\bNDArray\b")


def _buffers(text: str) -> str:
    text = re.sub(r"^import numpy\n|^from numpy\.typing import NDArray\n", "", text, flags=re.M)
    text = _NDARRAY.sub("Buffer", text)
    if "Buffer" in text:
        text = re.sub(
            r"^from collections\.abc import ", "from collections.abc import Buffer, ", text, count=1, flags=re.M
        )
        if "import Buffer" not in text:
            text = re.sub(r'^("""[^\n]*"""\n)', r"\1\nfrom collections.abc import Buffer\n", text, count=1)
    if not re.search(r"\bAnnotated\[", text):
        text = re.sub(r"^(from typing import .*)\bAnnotated, ", r"\1", text, count=1, flags=re.M)
        text = re.sub(r"^from typing import Annotated\n", "", text, flags=re.M)
    return re.sub(r"\n{3,}(?=(?:from|import) )", "\n\n", text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        stubs = generate(Path(tmp))
    if not args.check:
        for old in DEST.glob("*.pyi"):
            if old.name not in stubs:
                old.unlink()
        for name, text in stubs.items():
            (DEST / name).write_text(text)
        print(f"wrote {len(stubs)} stubs to {DEST}")
        return 0
    stale = 0
    names = sorted(set(stubs) | {p.name for p in DEST.glob("*.pyi")})
    for name in names:
        have = (DEST / name).read_text() if (DEST / name).exists() else ""
        want = stubs.get(name, "")
        if have != want:
            stale += 1
            sys.stdout.writelines(
                difflib.unified_diff(
                    have.splitlines(True), want.splitlines(True), f"checked-in/{name}", f"generated/{name}"
                )
            )
    if stale:
        print(f"\n{stale} stub file(s) are stale; run: make stubs", file=sys.stderr)
        return 1
    print(f"{len(names)} stubs are current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
