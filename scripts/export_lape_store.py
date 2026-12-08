"""Convert the shared 4096-dimensional LAPE parts to the inference store."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from theta.lape import LAPE_CONFIG


def export_lape_store(source: Path, output: Path) -> None:
    strings = {}
    for path in sorted((source / "strings").glob("part-*.parquet")):
        table = pq.read_table(path, columns=["key", "string"])
        for key, text in zip(
            table["key"].to_pylist(), table["string"].to_pylist(), strict=True
        ):
            strings.setdefault(key, text)

    output.mkdir(parents=True, exist_ok=True)
    seen = set()
    index = []
    blocks = []
    embedding_root = source / "embeddings" / "55e2b44d6d699b98"
    for path in sorted(embedding_root.glob("part-*.parquet")):
        table = pq.read_table(path, columns=["key", "embedding"])
        keys = table["key"].to_pylist()
        keep = []
        for row, key in enumerate(keys):
            if key not in seen:
                seen.add(key)
                keep.append(row)
                index.append(strings[key])
        if keep:
            values = (
                table["embedding"]
                .combine_chunks()
                .values.to_numpy(zero_copy_only=False)
            )
            values = values.reshape(len(keys), LAPE_CONFIG["producer_dim"])[
                keep, : LAPE_CONFIG["dim"]
            ]
            block = F.normalize(torch.from_numpy(values).float(), p=2, dim=1).half()
            blocks.append(block)
        print(f"{path.name}: {len(index):,} unique rows", flush=True)
    save_file({"embeddings": torch.cat(blocks)}, output / "lape.safetensors")
    (output / "lape_index.json").write_text(json.dumps(index) + "\n")
    (output / "lape_config.json").write_text(json.dumps(LAPE_CONFIG, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_lape_store(args.source, args.output)
