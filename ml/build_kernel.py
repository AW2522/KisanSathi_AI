"""
Builds a single-file Kaggle script kernel for ml/train_v2.py (Kaggle script kernels run one file).

    python ml/build_kernel.py convnext_tiny  <out_dir> [--smoke] [--cpu] [--slug kisansathi-v2-convnext]

ml/train.py is inlined first (without its __main__ block), then ml/train_v2.py.
"""

import json
import sys
from pathlib import Path

ML = Path(__file__).resolve().parent


def build(arch: str, out_dir: Path, smoke: bool, cpu: bool, slug: str, user: str = "abdulwadood200") -> Path:
    base = (ML / "train.py").read_text(encoding="utf-8")
    base = base[:base.rindex('if __name__ == "__main__":')]
    v2 = (ML / "train_v2.py").read_text(encoding="utf-8").replace("from __future__ import annotations\n", "")
    header = (f'import os\nos.environ["KS_ARCH"] = "{arch}"\n' + ('os.environ["KS_SMOKE"] = "1"\n' if smoke else ""))
    code = base.replace("from __future__ import annotations\n", "from __future__ import annotations\n" + header, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_v2_kernel.py").write_text(code + "\n\n# ---- ml/train_v2.py ----\n" + v2, encoding="utf-8")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "train_v2_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": not cpu, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [], "kernel_sources": [], "competition_sources": []}
    if not cpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


if __name__ == "__main__":
    args = sys.argv[1:]
    slug = args[args.index("--slug") + 1] if "--slug" in args else f"kisansathi-v2-{args[0].replace('_', '-')}"
    print(build(args[0], Path(args[1]), "--smoke" in args, "--cpu" in args, slug))
