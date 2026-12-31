"""Resume HuggingFace Things-EEG download into D:/git/NeuroBridge/data (sequential + retries)."""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

# Official huggingface.co often resets in CN; set before hub import.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import hf_hub_download, list_repo_tree

REPO = "Feronl/NeuroBridge"
LOCAL = Path(r"D:\git\NeuroBridge\data")


def _list_things_eeg(retries: int = 8) -> list[tuple[str, int]]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(
                f"Listing remote things_eeg files "
                f"(endpoint={os.environ.get('HF_ENDPOINT')}, attempt {attempt})...",
                flush=True,
            )
            files: list[tuple[str, int]] = []
            for item in list_repo_tree(REPO, repo_type="dataset", recursive=True):
                path = getattr(item, "path", None) or getattr(item, "rfilename", None)
                if not path or not path.startswith("things_eeg/"):
                    continue
                item_type = getattr(item, "type", None)
                # RepoFile has size; RepoFolder does not / type==directory
                if item_type == "directory" or not hasattr(item, "size"):
                    continue
                size = int(getattr(item, "size", 0) or 0)
                # skip empty placeholder / non-files
                if size <= 0 and not path.rsplit("/", 1)[-1].count("."):
                    continue
                files.append((path, size))
            files.sort(key=lambda x: (0 if "/preprocessed_eeg/" in x[0] else 1, x[0]))
            return files
        except Exception as e:
            last_err = e
            print(f"  list FAIL attempt {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(60, 5 * attempt))
    assert last_err is not None
    raise last_err


def main() -> int:
    files = _list_things_eeg()
    print(f"Remote files: {len(files)}", flush=True)

    def local_ok(rel: str, size: int) -> bool:
        p = LOCAL / rel
        if not p.is_file():
            return False
        if size and p.stat().st_size != size:
            return False
        return True

    missing = [(p, s) for p, s in files if not local_ok(p, s)]
    print(f"Missing/incomplete: {len(missing)}", flush=True)
    for p, s in missing[:30]:
        lp = LOCAL / p
        cur = lp.stat().st_size if lp.is_file() else 0
        print(f"  need {s / 1e9:.2f}GB cur={cur / 1e9:.2f}GB  {p}", flush=True)

    ok = 0
    fail: list[str] = []
    for i, (rel, size) in enumerate(missing, 1):
        print(f"\n[{i}/{len(missing)}] {rel} ({size / 1e9:.2f} GB)", flush=True)
        for attempt in range(1, 9):
            try:
                t0 = time.time()
                out = hf_hub_download(
                    repo_id=REPO,
                    repo_type="dataset",
                    filename=rel,
                    local_dir=str(LOCAL),
                )
                dt = time.time() - t0
                sz = Path(out).stat().st_size
                print(
                    f"  OK size={sz / 1e9:.2f}GB in {dt:.1f}s (attempt {attempt})",
                    flush=True,
                )
                ok += 1
                break
            except Exception as e:
                print(
                    f"  FAIL attempt {attempt}: {type(e).__name__}: {e}",
                    flush=True,
                )
                if attempt == 8:
                    fail.append(rel)
                    traceback.print_exc()
                else:
                    time.sleep(min(60, 5 * attempt))

    print(f"\nDONE ok={ok} fail={len(fail)}", flush=True)
    for f in fail:
        print("FAIL", f, flush=True)
    return 0 if not fail else 2


if __name__ == "__main__":
    raise SystemExit(main())
