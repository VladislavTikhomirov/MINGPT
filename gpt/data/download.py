"""Download tiny-shakespeare if not present."""
import urllib.request
from pathlib import Path

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def ensure_tiny_shakespeare(path: str | Path = "data/tiny_shakespeare.txt") -> Path:
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading tiny shakespeare -> {path}")
    urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    print(f"got {path.stat().st_size} bytes")
    return path


if __name__ == "__main__":
    ensure_tiny_shakespeare()
