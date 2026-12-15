"""No-clobber writes: if the target exists, write name_v2.ext, name_v3.ext, ... instead."""
from pathlib import Path


def new_path(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while (path.with_name(f"{path.stem}_v{n}{path.suffix}")).exists():
        n += 1
    return path.with_name(f"{path.stem}_v{n}{path.suffix}")


def write_new(path: Path, text: str) -> Path:
    p = new_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as f:       # "x" fails rather than overwrite
        f.write(text)
    print(f"wrote {p}")
    return p
