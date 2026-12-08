# tonelift: adapting a tonal ASR model through Theta's latent space

Does a weight change that Theta's decoder can express adapt a Fongbe ASR model
to tones better than a plain weight change of the same tensors?

The experiment takes a working CTC model, picks a few tensors at its top, and
adapts them to speakers the model has never heard, three ways:

| arm | what Adam updates |
|---|---|
| `weights` | the tensors themselves |
| `lora` | a low-rank update of the tensors |
| `theta` | Theta's latents `z`, with weights `W(z) = W0 + D(z) - D(z0)` |

`D` is the frozen Theta decoder and `z0` the latents of the original weights
`W0`. The subtraction makes the run start exactly at the working model
(`W(z0) = W0`), whatever the decoder's reconstruction error is; this is the
recipe of [`notebooks/train.ipynb`](../../notebooks/train.ipynb), extended to
several windows and to a subset of a larger model
([`anchored.py`](anchored.py)).

All arms see the same batches in the same order for the same number of steps.
Each arm's learning rate and stopping step are chosen on dev speakers, and the
table is computed on a third, disjoint set of test speakers.

## What is measured

Scores ([`tone.py`](tone.py)), all on NFD-normalized text:

- **SER tonal**: syllable error rate with tone marks, the headline number.
- **SER toneless**: the same after removing tone marks, so segmental errors only.
- **tone error**: among syllables whose segments were recognized, the share
  with wrong tone marks. This isolates tone from everything else.

Checks and controls:

- **start check**: largest difference between `W(z0)` and `W0`, and between
  their logits. Must be at rounding level.
- **`theta_reconstruction`**: the model with `D(z0)` in place of `W0`, which
  shows what the anchoring avoids.
- **`control_random_weights`**, **`control_shuffled_theta`**,
  **`control_random_latent`**: changes with the same resulting weight-change
  norm as the Theta result but no learned content: Gaussian noise per tensor,
  the Theta change with its entries permuted, and a random latent step whose
  size is searched until the decoded change has that norm. Equal latent steps
  are amplified very differently by the decoder, so controls are matched on the
  weight change, not on the latent step.
- **differences**: 95% bootstrap intervals over test speakers.
- **geometry**: norm and effective rank of each arm's change, and the overlap
  of the top singular subspaces of the Theta change with the other arms'
  (as projector overlaps, which stay defined when singular values are close).

## Run

```bash
pip install wsl-theta soundfile
huggingface-cli download JaimeMaLangue/JML-fon-speech-v1 transcribed.csv audio_transcribed_000.tar \
    --repo-type dataset --local-dir data/jml
(cd data/jml && tar -xf audio_transcribed_000.tar)

python -m experiments.tonelift.run --manifest data/jml/transcribed.csv --out artifacts/tonelift
```

The manifest is a CSV with `audio_path`, `transcription`, `speaker_id` and
`duration`; audio is 16 kHz mono. `--model` takes any `Wav2Vec2ForCTC`
checkpoint with a stable-layer-norm encoder, `--select` the regexes of the
tensors to adapt, `--theta` the Theta checkpoint. The model below the lowest
adapted layer is run once and its outputs cached, so every training step only
replays the top; with a GPU, raise `--steps` and the split sizes.

`results.json` holds everything above; `delta-<arm>.safetensors` is each arm's
weight change. To bake one into the model and time it on a single CPU thread:

```bash
python -m experiments.tonelift.export --delta artifacts/tonelift/delta-theta.safetensors \
    --save artifacts/tonelift/model --manifest data/jml/transcribed.csv
```

Theta is only used to find the change. The exported model has the baseline's
tensors and runs without it.

## Memory

`AnchoredLatent.weights()` builds the graph through the decoder for all windows
at once. `leaf_weights()` and `pull_back()` do the same step in two passes:
the task loss is differentiated to the weights first, then that gradient is
pulled through the decoder one batch of windows at a time, so memory stays
that of one batch however many tensors are adapted.
