"""Bake a weight change into the ASR model and measure what the result costs on one CPU thread.

Theta is needed only to find the change.  The exported model has the same
tensors as the baseline, so it runs without Theta; this script checks its
real-time factor and peak memory the way a frugal-inference rule would see it.
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Professor/mms-300m-fongbe")
    p.add_argument("--delta", help="delta-<arm>.safetensors written by run.py")
    p.add_argument("--save", help="directory to save the changed model to")
    p.add_argument("--manifest", help="CSV with audio_path and duration, to time the model on")
    p.add_argument("--audio-root", default=None)
    p.add_argument("--utterances", type=int, default=20)
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    processor = AutoProcessor.from_pretrained(args.model)
    model = Wav2Vec2ForCTC.from_pretrained(args.model).eval()
    if args.delta:
        state = model.state_dict()
        delta = load_file(args.delta)
        if any(key not in state for key in delta):
            raise SystemExit("this change adds tensors the model does not have (run.py --head-width); it cannot be baked into the checkpoint")
        for key, value in delta.items():
            state[key] += value.to(state[key])
    if args.save:
        model.save_pretrained(args.save)
        processor.save_pretrained(args.save)
    if not args.manifest:
        return
    import soundfile as sf

    root = Path(args.audio_root or Path(args.manifest).parent)
    with open(args.manifest, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if (root / row["audio_path"]).exists()][: args.utterances]
    audio_seconds = compute_seconds = 0.0
    for row in rows:
        audio, rate = sf.read(root / row["audio_path"], dtype="float32")
        started = time.perf_counter()
        with torch.inference_mode():
            inputs = processor(audio, sampling_rate=rate, return_tensors="pt").input_values
            processor.tokenizer.decode(model(inputs).logits[0].argmax(-1))
        compute_seconds += time.perf_counter() - started
        audio_seconds += len(audio) / rate
    print(json.dumps({
        "utterances": len(rows),
        "threads": torch.get_num_threads(),
        "real_time_factor": round(compute_seconds / audio_seconds, 3),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }))


if __name__ == "__main__":
    main()
