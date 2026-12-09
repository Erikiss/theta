"""Does a Theta-shaped weight change adapt a tonal ASR model better than a plain one?

Adapts a few tensors at the top of a Wav2Vec2 CTC model to speakers it has
never heard, three ways with the same data, batches and number of steps:

    weights  Adam on the tensors themselves
    lora     Adam on a low-rank update of the tensors
    theta    Adam on Theta's latents, W(z) = W0 + D(z) - D(z0)

and scores each on held-out speakers, together with controls that have the
same weight-change norm as the Theta result but no learned content.  See
README.md in this directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from experiments.tonelift import anchored as A
from experiments.tonelift import factor, tone


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="CSV with audio_path, transcription, speaker_id, duration")
    p.add_argument("--audio-root", default=None, help="directory audio_path is relative to (default: the manifest's)")
    p.add_argument("--model", default="Professor/mms-300m-fongbe")
    p.add_argument("--theta", default="weightspacelabs/theta-200M")
    p.add_argument("--select", nargs="+", default=[r"layers\.23\.attention\.out_proj", r"encoder\.layer_norm", r"lm_head"], help="regexes of the state-dict keys to adapt")
    p.add_argument("--arms", nargs="+", default=["weights", "lora", "theta"], choices=["weights", "lora", "theta"])
    p.add_argument("--lr-weights", nargs="+", type=float, default=[3e-5, 1e-4, 3e-4])
    p.add_argument("--lr-lora", nargs="+", type=float, default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--lr-theta", nargs="+", type=float, default=[0.01, 0.03])
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--no-shell", action="store_true", help="do not keep the latents on the prior's shell")
    p.add_argument("--factor-weight", type=float, default=0.0, help="adds this times (1 - tone unification of lm_head on dev frames) to the loss: positive pushes the tone readout towards unified, negative towards fractured (see factor.py)")
    p.add_argument("--head-width", type=int, default=0, help="widen the CTC head: adds a hidden layer of this many units next to lm_head, starting at zero output, and adapts it too")
    p.add_argument("--head-sparsity", type=float, default=None, help="with --head-width: make the hidden layer a gated sparse dictionary head and weigh its sparsity penalty by this")
    p.add_argument("--lape-url", default="https://openrouter.ai/api/v1/embeddings", help="OpenAI-style embeddings endpoint serving qwen/qwen3-embedding-8b, for tensors Theta's bundled store lacks (key from LAPE_API_KEY)")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-dev", type=int, default=150)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--per-speaker", type=int, default=20, help="most utterances taken from one speaker")
    p.add_argument("--max-seconds", type=float, default=12.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="artifacts/tonelift")
    return p.parse_args()


# ---------------------------------------------------------------- data


def split_speakers(args, encodable) -> dict[str, list[dict]]:
    """Speaker-disjoint test, dev and train utterances, chosen by a seeded hash."""
    root = Path(args.audio_root or Path(args.manifest).parent)
    by_speaker: dict[str, list[dict]] = {}
    with open(args.manifest, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["path"] = str(root / row["audio_path"])
            if float(row["duration"]) <= args.max_seconds and Path(row["path"]).exists() and encodable(row["transcription"]):
                by_speaker.setdefault(row["speaker_id"], []).append(row)
    order = sorted(by_speaker, key=lambda s: hashlib.sha256(f"{args.seed}:{s}".encode()).hexdigest())
    splits: dict[str, list[dict]] = {"test": [], "dev": [], "train": []}
    wanted = {"test": args.n_test, "dev": args.n_dev, "train": args.n_train}
    names = iter(splits)
    name = next(names)
    for speaker in order:
        while len(splits[name]) >= wanted[name]:
            name = next(names, None)
            if name is None:
                return splits
        room = min(args.per_speaker, wanted[name] - len(splits[name]))
        splits[name] += by_speaker[speaker][:room]
    return splits


# ---------------------------------------------------------------- model


class WideHead(nn.Module):
    """A hidden layer next to the linear CTC head.  Its output layer starts at zero, so the model is unchanged.

    With ``sparse``, the hidden layer is the gated sparse head of SpaRTran
    ("Simplicity is Key", after Rajamanoharan et al.'s gated SAE): the columns
    of ``up.weight`` are a dictionary over the classes, more atoms than
    classes, and each frame may use only the atoms whose gate is open,

        logits += up(leaky_relu(scale * pre + shift) * 1[pre > 0]),  pre = down(hidden).

    The step function passes no gradient, so the gates learn through
    ``auxiliary``: the same output computed from ``relu(pre)`` with the
    dictionary held fixed.  ``gate`` holds ``pre`` for the sparsity penalty.
    """

    def __init__(self, features: int, width: int, classes: int, sparse: bool = False) -> None:
        super().__init__()
        self.down = nn.Linear(features, width)
        self.up = nn.Linear(width, classes)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.sparse = sparse
        if sparse:
            self.scale = nn.Parameter(torch.zeros(width))
            self.shift = nn.Parameter(torch.zeros(width))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        pre = self.down(hidden)
        if not self.sparse:
            return self.up(F.gelu(pre))
        self.gate = pre
        self.active = (pre > 0).float().mean()
        self.auxiliary = F.linear(F.relu(pre), self.up.weight.detach(), self.up.bias.detach())
        return self.up(F.leaky_relu(pre * self.scale.exp() + self.shift, 0.01) * (pre > 0))


WIDE = "lm_head_wide."  # state-dict prefix of the WideHead tensors


class Top(nn.Module):
    """The encoder layers from ``cut`` on, the final layer norm and the CTC head."""

    def __init__(self, model, cut: int, wide: WideHead | None = None) -> None:
        super().__init__()
        self.wide = wide
        encoder = model.wav2vec2.encoder
        self.layers = nn.ModuleList(list(encoder.layers)[cut:])
        self.layer_norm = encoder.layer_norm
        self.lm_head = model.lm_head

    def forward(self, hidden: torch.Tensor, head: bool = True) -> torch.Tensor:
        """Logits, or with ``head=False`` the hidden states the head reads."""
        for layer in self.layers:
            hidden = layer(hidden)
            hidden = hidden if torch.is_tensor(hidden) else hidden[0]
        hidden = self.layer_norm(hidden)
        if not head:
            return hidden
        logits = self.lm_head(hidden)
        if self.wide is None:
            return logits
        self.wide.output = self.wide(hidden)
        return logits + self.wide.output


def cache_features(model, processor, rows, cut, device, path: Path):
    """Hidden states entering layer ``cut`` for every utterance (float16), cached on disk."""
    import soundfile as sf

    key = hashlib.sha256(json.dumps([cut, model.config._name_or_path, [r["path"] for r in rows]]).encode()).hexdigest()[:16]
    file = path / f"features-{key}.pt"
    if file.exists():
        return torch.load(file)
    top, features = Top(model, cut), []
    for n, row in enumerate(rows):
        audio, rate = sf.read(row["path"], dtype="float32")
        assert rate == 16000 and audio.ndim == 1, f"{row['path']}: expected 16 kHz mono"
        inputs = processor(audio, sampling_rate=rate, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            out = model(inputs, output_hidden_states=True)
            if n == 0:  # the replay of the top must be the model
                replay = top(out.hidden_states[cut])
                gap = (replay - out.logits).abs().max().item()
                assert replay.shape == out.logits.shape and gap < 1e-3, f"top replay differs from the model by {gap}: unsupported encoder"
        features.append(out.hidden_states[cut][0].half().cpu())
        if n % 100 == 0:
            print(f"  features {n}/{len(rows)}", flush=True)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(features, file)
    return features


# ---------------------------------------------------------------- training


class Task:
    """CTC loss and scoring of the top of the model, as a function of the adapted weights."""

    def __init__(self, top, names, tokenizer, blank, features, rows, device) -> None:
        self.top, self.names, self.tokenizer, self.blank, self.device = top, names, tokenizer, blank, device
        self.features, self.rows = features, rows
        self.table = factor.tone_table(tokenizer.get_vocab())
        self.probes = 6
        self.sparsity = 0.0
        self.targets = {
            split: [torch.tensor(tokenizer(target_text(r["transcription"])).input_ids) for r in rows[split]]
            for split in rows
        }

    def unification(self, weights: A.Delta, on_weights: bool = False) -> torch.Tensor:
        """Tone unification of the CTC head (factor.py) on the frames of a few dev utterances.

        ``on_weights`` scores the head's rows themselves, which says less: see factor.py.
        """
        if on_weights:
            return factor.unification(weights["lm_head.weight"], self.table)
        logits = [self.logits(weights, "dev", i) for i in range(0, len(self.features["dev"]), max(len(self.features["dev"]) // self.probes, 1))]
        return factor.unification_logits(torch.cat(logits), self.table)

    def logits(self, weights: A.Delta, split: str, i: int) -> torch.Tensor:
        named = {self.names[key]: value for key, value in weights.items()}
        hidden = self.features[split][i].float().to(self.device)[None]
        return functional_call(self.top, named, (hidden,))[0]

    def ctc(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = logits.log_softmax(-1)
        return F.ctc_loss(log_probs[:, None], target[None], [len(log_probs)], [len(target)], blank=self.blank, reduction="sum", zero_infinity=True) / max(len(target), 1)

    def loss(self, weights: A.Delta, split: str, batch: list[int]) -> torch.Tensor:
        """Mean CTC loss per target character; for a sparse wide head plus its sparsity penalty and auxiliary loss."""
        losses = []
        wide = self.top.wide
        for i in batch:
            logits = self.logits(weights, split, i)
            target = self.targets[split][i].to(self.device)
            loss = self.ctc(logits, target)
            if wide is not None and wide.sparse:
                linear = (logits - wide.output[0]).detach()
                loss = loss + self.sparsity * F.relu(wide.gate[0]).sum(-1).mean() + self.ctc(linear + wide.auxiliary[0], target)
            losses.append(loss)
        return torch.stack(losses).mean()

    @torch.no_grad()
    def agreement(self, weights: A.Delta, split: str = "test", utterances: int = 60) -> dict[str, float]:
        """Tone agreement (factor.py) and, for a sparse wide head, the share of open gates, on some utterances."""
        logits, active = [], []
        for i in range(min(utterances, len(self.rows[split]))):
            logits.append(self.logits(weights, split, i))
            if self.top.wide is not None and self.top.wide.sparse:
                active.append(float(self.top.wide.active))
        result = {"agreement": float(factor.tone_agreement(torch.cat(logits), self.table))}
        return {**result, "open_gates": sum(active) / len(active)} if active else result

    @torch.no_grad()
    def score(self, weights: A.Delta, split: str) -> list[dict[str, int]]:
        """Error counts of every utterance of the split."""
        result = []
        for i, row in enumerate(self.rows[split]):
            text = self.tokenizer.decode(self.logits(weights, split, i).argmax(-1))
            result.append(tone.counts(row["transcription"], text))
        return result


def target_text(text: str) -> str:
    """The transcription as the baseline writes it: normalized, tones precomposed (NFC)."""
    return unicodedata.normalize("NFC", tone.normalize(text))


def total(per_utterance: list[dict[str, int]]) -> dict[str, float]:
    return tone.rates({key: sum(c[key] for c in per_utterance) for key in per_utterance[0]})


def train(task: Task, args, params, weights_fn, lr, backward=None, after_step=None):
    """Adam on ``params``; returns the weight change with the best dev score and its history.

    Every arm sees the same batches in the same order.
    """
    optimizer = torch.optim.Adam(params, lr=lr)
    order = random.Random(args.seed)
    indices: list[int] = []
    best = {"ser_tonal": float("inf")}
    history = []
    for step in range(1, args.steps + 1):
        if len(indices) < args.batch_size:
            indices = order.sample(range(len(task.rows["train"])), len(task.rows["train"]))
        batch, indices = indices[: args.batch_size], indices[args.batch_size :]
        weights = weights_fn()
        loss = task.loss(weights, "train", batch)
        if args.factor_weight:
            loss = loss + args.factor_weight * (1 - task.unification(weights))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if backward is not None:
            backward(weights)
        optimizer.step()
        if after_step is not None:
            after_step()
        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                current = {key: value.detach().clone() for key, value in weights_fn().items()}
            dev = total(task.score(current, "dev"))
            dev["unification"] = float(task.unification(current))
            dev["unification_weights"] = float(task.unification(current, on_weights=True))
            history.append({"step": step, "train_loss": loss.item(), **dev})
            print(f"    step {step:4d}  loss {loss.item():.3f}  dev SER {dev['ser_tonal']:.2f}  toneless {dev['ser_toneless']:.2f}  tone {dev['tone_error']:.2f}  unified {dev['unification']:.3f}", flush=True)
            if dev["ser_tonal"] < best["ser_tonal"]:
                best = {"step": step, "weights": current, **dev}
    return best, history


def fetch_lape(url: str, tensors: A.Delta) -> A.Delta:
    """Theta's layer-position embeddings for tensors its bundled store does not know."""
    if not tensors:
        return {}
    import os
    import urllib.request

    from theta.lape import LAPE_CONFIG, LAYER_PROMPT, layer_string

    texts = [LAYER_PROMPT + layer_string(key, tuple(value.shape)) for key, value in tensors.items()]
    request = urllib.request.Request(
        url,
        json.dumps({"model": LAPE_CONFIG["api_model"], "input": texts}).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('LAPE_API_KEY', 'sk-or-v1-none')}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = sorted(json.load(response)["data"], key=lambda item: item["index"])
    return {key: torch.tensor(item["embedding"]) for key, item in zip(tensors, data, strict=True)}


def bootstrap(a, b, rows, key=("syllable_errors", "syllables"), n=2000, seed=0) -> list[float]:
    """95% interval of rate(a) - rate(b) in percent points, resampling test speakers."""
    speakers: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        speakers.setdefault(row["speaker_id"], []).append(i)
    groups, rng, diffs = list(speakers.values()), random.Random(seed), []
    for _ in range(n):
        picked = [i for group in rng.choices(groups, k=len(groups)) for i in group]
        rate = lambda c: 100 * sum(c[i][key[0]] for i in picked) / max(sum(c[i][key[1]] for i in picked), 1)
        diffs.append(rate(a) - rate(b))
    diffs.sort()
    return [round(diffs[int(0.025 * n)], 2), round(diffs[int(0.975 * n)], 2)]


# ---------------------------------------------------------------- main


def main() -> None:
    args = parse()
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    from theta import WeightSpacePipeline

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    model = Wav2Vec2ForCTC.from_pretrained(args.model).eval().to(device).requires_grad_(False)

    unknown = tokenizer.unk_token_id
    splits = split_speakers(args, lambda t: bool(target_text(t)) and unknown not in tokenizer(target_text(t)).input_ids)
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} utterances, {len({r['speaker_id'] for r in rows})} speakers")
    assert all(splits.values()), "a split is empty"

    selected = {key: value for key, value in model.state_dict().items() if any(re.search(pattern, key) for pattern in args.select) and value.is_floating_point()}
    assert "lm_head.weight" in selected, "--select must include lm_head.weight"
    layers = [int(m.group(1)) for key in selected if (m := re.search(r"encoder\.layers\.(\d+)\.", key))]
    cut = min(layers + [model.config.num_hidden_layers - 1])
    print(f"adapting {len(selected)} tensors, {sum(v.numel() for v in selected.values()):,} weights; replaying the model from layer {cut}")

    features = {name: cache_features(model, processor, rows, cut, device, out.parent / "tonelift-cache") for name, rows in splits.items()}
    wide = None
    if args.head_width:
        wide = WideHead(model.config.hidden_size, args.head_width, model.config.vocab_size, args.head_sparsity is not None).to(device).requires_grad_(False)
        selected.update({WIDE + key: value for key, value in wide.state_dict().items()})
        print(f"wide head: {args.head_width} hidden units, {sum(p.numel() for p in wide.parameters()):,} more weights")
    top = Top(model, cut, wide)
    by_id = {id(p): name for name, p in top.named_parameters()}
    names = {key: by_id[id(p)] for key, p in model.named_parameters() if key in selected}
    names.update({WIDE + key: "wide." + key for key in (wide.state_dict() if wide else {})})
    w0 = {key: value.detach().clone().to(device) for key, value in selected.items()}
    task = Task(top, names, tokenizer, model.config.pad_token_id, features, splits, device)
    task.sparsity = args.head_sparsity or 0.0

    results: dict = {"args": vars(args), "tensors": {k: list(v.shape) for k, v in w0.items()}, "splits": {n: {"utterances": len(r), "speakers": len({x["speaker_id"] for x in r})} for n, r in splits.items()}, "arms": {}}
    scores, deltas = {}, {}

    def report(name: str, delta: A.Delta | None, extra: dict | None = None) -> None:
        weights = w0 if delta is None else {key: w0[key] + delta[key].to(device) for key in w0}
        scores[name] = task.score(weights, "test")
        results["arms"][name] = {**total(scores[name]), "unification": float(task.unification(weights)), "unification_weights": float(task.unification(weights, on_weights=True)), **task.agreement(weights), "delta_norm": 0.0 if delta is None else A.norm(delta), **(extra or {})}
        print(f"{name}: " + "  ".join(f"{k} {v:.2f}" for k, v in results["arms"][name].items() if isinstance(v, float)), flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=1))

    report("baseline", None)
    results["dev_baseline"] = total(task.score(w0, "dev"))

    def best_of(name: str, lrs: list[float], make) -> None:
        """Train once per learning rate, keep the run with the best dev score."""
        runs = []
        for lr in lrs:
            print(f"  {name} lr={lr}", flush=True)
            started = time.time()
            best, history = train(task, args, lr=lr, **make())
            runs.append((best, {"lr": lr, "history": history, "seconds": round(time.time() - started)}))
        best, info = min(runs, key=lambda run: run[0]["ser_tonal"])
        deltas[name] = {key: (best["weights"][key] - w0[key]).cpu() for key in w0}
        report(name, deltas[name], {"lr": info["lr"], "best_step": best["step"], "dev_ser_tonal": best["ser_tonal"], "runs": [r[1] for r in runs]})

    if "weights" in args.arms:
        def make_weights():
            params = {key: nn.Parameter(value.clone()) for key, value in w0.items()}
            return {"params": list(params.values()), "weights_fn": lambda: params}
        best_of("weights", args.lr_weights, make_weights)

    if "lora" in args.arms:
        def make_lora():
            generator = torch.Generator().manual_seed(args.seed)
            low = {key: (nn.Parameter(torch.zeros(v.shape[0], args.lora_rank, device=device)), nn.Parameter((torch.randn(args.lora_rank, v.shape[1], generator=generator) / v.shape[1] ** 0.5).to(device))) for key, v in w0.items() if v.ndim == 2}
            full = {key: nn.Parameter(torch.zeros_like(v)) for key, v in w0.items() if v.ndim != 2}
            def weights_fn():
                return {key: w0[key] + (low[key][0] @ low[key][1] if key in low else full[key]) for key in w0}
            return {"params": [p for pair in low.values() for p in pair] + list(full.values()), "weights_fn": weights_fn}
        best_of("lora", args.lr_lora, make_lora)

    if "theta" in args.arms:
        pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(device)
        pipeline.model.requires_grad_(False)
        cpu_selected = {key: value.cpu() for key, value in selected.items()}
        lape = fetch_lape(args.lape_url, {key: value for key, value in cpu_selected.items() if key.startswith(WIDE)})
        latent = A.AnchoredLatent(pipeline, cpu_selected, lape or None, shell=not args.no_shell, batch_size=1 if device == "cpu" else 8)
        if pipeline.lape_resolver.store is not None:  # the bundled store is large and no longer needed
            pipeline.lape_resolver.store.__dict__.pop("embeddings", None)
        start = latent.z.detach().clone()
        with torch.no_grad():
            at_start = latent.weights()
            reconstruction = latent.decode(latent.z)
        zero = {key: w0[key] + (at_start[key] - w0[key]) for key in w0}
        results["theta"] = {
            "tokens": latent.n_tokens,
            "windows": len(latent.z),
            "start_max_abs_weight_gap": max(float((at_start[k] - w0[k]).abs().max()) for k in w0),
            "start_max_abs_logit_gap": max(float((task.logits(zero, "dev", i) - task.logits(w0, "dev", i)).abs().max()) for i in range(5)),
            "reconstruction_relative_error": {k: float((reconstruction[k] - w0[k]).norm() / w0[k].norm()) for k in w0},
        }
        print("theta start check:", {k: v for k, v in results["theta"].items() if k.startswith("start")})
        report("theta_reconstruction", {key: (reconstruction[key] - w0[key]).cpu() for key in w0})

        def make_theta():
            with torch.no_grad():
                latent.z.copy_(start)
            return {"params": [latent.z], "weights_fn": latent.leaf_weights, "backward": latent.pull_back, "after_step": latent.project}
        best_of("theta", args.lr_theta, make_theta)

        # Controls with the weight-change norm of the Theta result and no learned content.
        target = A.norm(deltas["theta"])
        generator = torch.Generator().manual_seed(args.seed + 1)
        report("control_random_weights", A.random_weight_control(deltas["theta"], generator))
        report("control_shuffled_theta", A.shuffled_control(deltas["theta"], generator))
        random_latent, scale = A.random_latent_control(latent, target, generator)
        report("control_random_latent", {k: v.cpu() for k, v in random_latent.items()}, {"latent_step": scale, "norm_matched": abs(A.norm(random_latent) - target) < 0.05 * target})

    # Which arms differ on the held-out speakers, and where the changes live.
    pairs = [(a, "baseline") for a in scores if a != "baseline"] + [("theta", b) for b in ("weights", "lora") if "theta" in scores and b in scores]
    results["differences"] = {
        f"{a} - {b}": {
            "ser_tonal": bootstrap(scores[a], scores[b], splits["test"]),
            "ser_toneless": bootstrap(scores[a], scores[b], splits["test"], ("flat_errors", "syllables")),
            "tone_error": bootstrap(scores[a], scores[b], splits["test"], ("tone_errors", "tone_pairs")),
        }
        for a, b in pairs
    }
    results["geometry"] = {
        name: {key: {"norm": float(value.norm()), "relative": float(value.norm() / w0[key].cpu().norm()), **({"effective_rank": A.effective_rank(value)} if value.ndim == 2 else {})} for key, value in delta.items()}
        for name, delta in deltas.items()
    }
    if "theta" in deltas:
        results["subspace_overlap_with_theta"] = {
            other: {key: A.subspace_overlap(deltas["theta"][key], deltas[other][key], rank=8) for key, value in w0.items() if value.ndim == 2}
            for other in deltas if other != "theta"
        }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    from safetensors.torch import save_file

    for name, delta in deltas.items():
        save_file(delta, out / f"delta-{name}.safetensors")

    print("\n| arm | SER tonal | SER toneless | tone error | CER | unified | ‖ΔW‖ |\n|---|---:|---:|---:|---:|---:|---:|")
    for name, r in results["arms"].items():
        print(f"| {name} | {r['ser_tonal']:.2f} | {r['ser_toneless']:.2f} | {r['tone_error']:.2f} | {r['cer']:.2f} | {r['unification']:.3f} | {r['delta_norm']:.3f} |")
    for name, d in results["differences"].items():
        print(f"{name}: SER tonal {d['ser_tonal']}, toneless {d['ser_toneless']}, tone error {d['tone_error']} (95% over test speakers)")


if __name__ == "__main__":
    main()
