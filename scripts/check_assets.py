"""Check the author preprint, released figures, tables and evaluation panels."""

from hashlib import sha256
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def main():
    lines = (ROOT / "paper/SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {p for folder in ("data", "paper") for p in (ROOT / folder).rglob("*")
                if p.is_file() and p.name != "SHA256SUMS"}
    for line in lines:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if path not in expected or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected or modified asset: {name}")
        expected.remove(path)
    if expected:
        raise ValueError(f"Missing checksums for {expected}")
    for file in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf-8")):
            if "://" not in link and not (file.parent / link.split("#")[0]).exists():
                raise ValueError(f"Missing target in {file.name}: {link}")
    print(f"Verified {len(lines)} archival assets and local documentation links.")


if __name__ == "__main__":
    main()
