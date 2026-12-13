#!/usr/bin/env python3
"""Emit a llama-quantize --tensor-type-file map from an existing pack, so a rebuild from BF16 reproduces it.

The pack already carries the types we want for the experts, the PLE tables and the embeddings; the only
tensors the dense-Q4 recipe changes are the ones the pack stores at --from-type.  So read the pack's header
(read-only, no GPU, no data pass) and print one `<name>=<type>` line per tensor:

  * tensors at --from-type  -> --to-type   (default Q6_K -> Q4_K: the 519 dense tensors plus output.weight)
  * every other tensor      -> its own type in the pack, unchanged

Usage (inside the build container, where gguf-py is installed):
    python3 type_map_from_pack.py --pack /models/.../-ple16.gguf --out /tmp/map.txt
    python3 type_map_from_pack.py --pack ... --out /tmp/map.txt --dry-run   # just count

Then:
    llama-quantize --allow-requantize --imatrix <imat> --tensor-type-file /tmp/map.txt \
        <BF16 shard 00001> <out.gguf> copy
"""

from __future__ import annotations

import argparse
import collections

from gguf import GGMLQuantizationType, GGUFReader


def type_name(t: int) -> str:
    try:
        return GGMLQuantizationType(int(t)).name
    except ValueError:
        return str(int(t))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="the pack GGUF whose types we want to reproduce")
    ap.add_argument("--out", required=True, help="where to write the <name>=<type> map")
    ap.add_argument("--from-type", default="Q6_K", help="type in the pack that the recipe lowers")
    ap.add_argument("--to-type", default="Q4_K", help="type the lowered tensors become")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    r = GGUFReader(a.pack, "r")
    counts = collections.Counter()
    lines = []
    for name, ti in r.tensors.items():
        cur = type_name(ti.tensor_type)
        counts[cur] += 1
        new = a.to_type if cur == a.from_type else cur
        lines.append("%s=%s" % (name, new))

    lowered = counts.get(a.from_type, 0)
    print("  tensors: %d | %s" % (len(lines), dict(sorted(counts.items()))))
    print("  %s -> %s: %d tensors" % (a.from_type, a.to_type, lowered))
    if a.dry_run:
        print("  dry run, nothing written")
        return 0
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("  wrote %s (%d lines)" % (a.out, len(lines)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
