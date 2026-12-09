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

## First results

One CPU run each, one seed, on a stand-in for a competition setup: the public
[`Professor/mms-300m-fongbe`](https://huggingface.co/Professor/mms-300m-fongbe)
model, the first audio archive of the public
[JML Fongbe corpus](https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1)
and `theta-200M`. 600 training utterances from 88 speakers, 150 dev
utterances from 22, 300 test utterances from 32, no speaker shared. The
baseline was trained on another corpus and writes almost no tones on this one
(tone error 47%), so the adaptation mostly has to teach the top of the model
to write tones.

### Head: `lm_head` and the final layer norm (77,898 weights, 305 Theta tokens)

400 steps of 8 utterances. Learning rates tried: `weights` 1e-4 to 0.1,
`lora` 1e-3 to 0.1, `theta` 1e-3 to 0.3; each arm's best on dev lies inside
its range. Test speakers, percent:

| arm | SER tonal | SER toneless | tone error | CER | ‖ΔW‖ |
|---|---:|---:|---:|---:|---:|
| baseline | 64.07 | 29.55 | 47.46 | 29.28 | 0 |
| `weights` (lr 0.01) | **45.76** | 28.59 | **23.29** | 22.90 | 47.5 |
| `lora` (rank 8, lr 0.01) | 47.21 | 28.86 | 25.29 | 23.70 | 32.7 |
| `theta` (lr 0.1) | 48.16 | 28.78 | 26.66 | 24.29 | 23.9 |
| `theta_reconstruction` | 64.00 | 29.98 | 47.49 | 29.55 | 8.5 |
| `control_random_weights` | 64.19 | 30.17 | 47.46 | 29.89 | 23.9 |
| `control_shuffled_theta` | 64.85 | 30.42 | 47.55 | 29.70 | 23.9 |

- **The Theta change carries real tone information.** It cuts the tone error
  from 47.5% to 26.7% on unseen speakers (95% interval of the difference
  −22.8 to −18.7 points) and leaves the toneless SER where it was. Changes of
  the same norm without learned content do nothing to the tone error.
- **It does not beat plain fine-tuning of the same tensors.** `theta` minus
  `weights`: +1.6 to +3.2 points SER tonal, +2.3 to +4.5 points tone error.
  The best `lora` run is about one point ahead of it as well (47.2 against
  48.2; the two come from separate runs, so there is no interval).
- **It is not faster either.** At every evaluation step the best `weights`
  run is ahead of the best `theta` run (dev SER tonal after 50 steps: 52.2
  against 57.8), and a step through the decoder took about 1.1 s against
  0.4 s here.
- **The start is exact, the reconstruction is not.** `W(z0)` differs from
  `W0` by 7e-9 and its logits by 2e-6. `D(z0)` alone is 26% to 172% away from
  these tensors in relative norm. That the reconstructed head still scores
  like the baseline says these tensors tolerate that error; it is not
  evidence that Theta reproduced them.
- **Where the changes live.** The top-8 output (class) subspace of Theta's
  change to `lm_head.weight` overlaps the fine-tuning change by 0.54 (chance
  0.11), its input subspace by 0.15 (chance 0.008): the two find related
  output directions and mostly different input directions. Theta's change has
  the higher effective rank (64 against 49).
- `control_random_latent` could not be matched in norm: on the shell a fully
  random latent decodes to a change of norm 14.6, less than the trained
  change, and destroys the model (SER above 100%). The trained latents moved
  the weights further than a random latent does while keeping the model
  working.

### Block: the above plus `layers.23.attention.out_proj` (1,127,498 weights, 4,405 Theta tokens in 3 windows)

150 steps of 8 utterances. Learning rates: `weights` 3e-4 to 0.01, `lora`
3e-3 to 0.03, `theta` 0.03 and 0.1. The best `lora` rate is the largest one
tried, so that arm may be under-tuned.

| arm | SER tonal | SER toneless | tone error | CER | ‖ΔW‖ |
|---|---:|---:|---:|---:|---:|
| baseline | 64.07 | 29.55 | 47.46 | 29.28 | 0 |
| `weights` (lr 0.003) | **48.60** | 29.31 | **26.97** | 25.00 | 36.0 |
| `lora` (rank 8, lr 0.03) | 50.03 | 29.42 | 28.61 | 25.63 | 69.5 |
| `theta` (lr 0.03) | 51.02 | 29.15 | 30.38 | 25.43 | 127.3 |
| `theta_reconstruction` | 64.15 | 29.41 | 47.62 | 29.03 | 40.9 |
| `control_random_weights` | 64.15 | 29.67 | 47.46 | 29.19 | 127.3 |
| `control_shuffled_theta` | 64.12 | 29.98 | 47.61 | 29.48 | 127.3 |

The picture is the same with a full attention matrix in the latent space:
`theta` minus `weights` is +1.8 to +3.1 points SER tonal and +2.7 to +4.2
points tone error, `theta` minus `lora` +0.2 to +1.7 points SER tonal, and
`weights` leads at every evaluation step but the first. A Theta step took
about 16 s on this CPU against 0.7 s. Start check: weights 3e-8, logits 3e-6.

Theta moved `out_proj.weight` by twice its own norm, at an effective rank of
524 where fine-tuning's change has 225, and still kept the toneless SER.
Its top-8 subspaces overlap those of the fine-tuning change by 0.19 (output)
and 0.33 (input) against a chance level of 0.008, and those of the low-rank
change by 0.09. Noise of the same norm on these tensors changes nothing,
which also says the last layer's attention output has little leverage on the
result here.

### Exported model

The baseline with the Theta change of the block run baked in, 15 utterances
on one CPU thread: real-time factor 0.48, peak memory 2.01 GB, 315.5 M
parameters. Theta adds nothing at inference, but this stand-in model itself
sits at a 2 GB limit.

## What these runs do and do not show

- On this model and data, with `theta-200M`, the latent parameterization is a
  working way to learn tones and a worse one than Adam on the same weights,
  in quality per step and far more in time per step.
- One seed, 300 test utterances, at most 400 steps, tensors at the very top
  of the model only. Tensors deeper in the encoder, where tone has to be
  extracted from the acoustics, were not tried: the feature cache has to be
  cut below them and a Theta step grows with the number of tokens.
- The baseline comes from another corpus, so part of every arm's gain is
  learning this corpus's way of writing tones, not hearing them better.
- `theta-1B` and `theta-3B`, more steps and a GPU are untested.
- The syllable segmentation is an approximation, not a competition's scorer.

## Turning the tone readout towards unified or fractured

Kumar, Clune, Lehman and Stanley's
[fractured entangled representation hypothesis](https://arxiv.org/abs/2505.11581)
contrasts a unified factored representation, where a regularity is
represented once and reused, with a fractured entangled one. The paper gives no
number for it. [`factor.py`](factor.py) defines one for this model: the
vocabulary has every vowel with every tone as its own character, so tone is a
regularity across vowels, and

- **unification** is the share of what the tones add to the vowels' logits
  that is the same for all five vowels (1 unified, 0.2 for unrelated
  directions), measured on real frames;
- **agreement** is a check that is never optimized: on the frames where the
  model emits a vowel, how well the five vowels' tone distributions agree
  (1 = the tone heard does not depend on the vowel).

`--factor-weight λ` adds `λ · (1 − unification)` on six dev utterances to the
loss of every arm. Head-only setting as above, best learning rates, 400
steps; unification and agreement on 60 test-speaker utterances that neither
training nor the regularizer saw (about 1,150 vowel frames):

| arm | λ | SER tonal | tone error | unification | agreement |
|---|---:|---:|---:|---:|---:|
| baseline | | 64.07 | 47.46 | 0.556 | 0.970 |
| `weights` | 0 | 45.76 | 23.29 | 0.379 | 0.838 |
| `weights` | +3 | 45.82 | 23.86 | 0.995 | 0.948 |
| `weights` | −3 | 46.19 | 24.47 | 0.005 | 0.777 |
| `theta` | 0 | 48.16 | 26.66 | 0.531 | 0.881 |
| `theta` | +3 | 48.78 | 27.06 | 0.996 | 0.968 |
| `theta` | −3 | 51.06 | 30.43 | 0.005 | 0.852 |

- **The dial works, also through Theta's latents, and carries over to unseen
  speakers.** Unification goes to either end, and the check that was not
  optimized moves the same way in both arms.
- **It is nearly free for fine-tuning and not for Theta when turned down.**
  `weights` stays within half a point of SER at both ends. `theta` loses 0.6
  points when turned up and 2.9 when turned down.
- **Without the dial, Theta is not clearly more unified.** Its agreement is a
  little higher than fine-tuning's in both settings (0.881 against 0.838 here,
  0.907 against 0.866 in the block run, where `lora` has 0.844), on one seed
  and without an interval. Unification itself shows no consistent order of
  the arms.
- **Being more unified did not buy accuracy here**: the unified solutions
  score like the others.
- The baseline's high agreement is that of a model that hardly writes tones.
- Two earlier versions of the score were useless and are worth knowing about.
  On the head's rows alone, unification can be driven from 0.001 to 0.998
  without changing the SER, by moving rows along directions the hidden states
  never take. `unification(..., frames)` with a constant logit offset left in
  rated every solution near 0.9. The score now uses frames and centers them;
  it still weighs all frames, most of which emit the CTC blank, which is why
  `tone_agreement` is reported next to it.

## A bigger head

`--head-width N` puts a hidden layer of `N` units next to the linear CTC head;
its output layer starts at zero, so the model is unchanged at the start and
all arms adapt it together with the selected tensors. With
`--head-sparsity λ` the hidden layer is the gated sparse head of SpaRTran
("Simplicity is Key: An Unsupervised Pretraining Approach for Sparse Radio
Channels", after the gated sparse autoencoder of Rajamanoharan et al.): the
output layer is a dictionary with more atoms than classes, each frame may use
only the atoms whose gate is open, and the gates learn through an auxiliary
loss with the dictionary held fixed. That paper uses the sparse head for
unsupervised pretraining and a separate, larger head downstream; here both
ideas are applied to the supervised head directly.

Tensors Theta's bundled store does not know get their layer-position
embeddings from `--lape-url` (for `lm_head.weight` the embedding served
there has cosine 0.997 with the stored one).

Head-only setting as above, `N = 256` (281,418 more weights, 1,405 Theta
tokens), 400 steps, `weights` at 1e-3 to 0.01, `theta` at 0.1 only, test
speakers:

| head | arm | SER tonal | tone error | agreement | open gates |
|---|---|---:|---:|---:|---:|
| linear | `weights` | 45.76 | 23.29 | 0.84 | |
| linear | `theta` | 48.16 | 26.66 | 0.88 | |
| wide | `weights` | **44.07** | **21.75** | 0.85 | |
| wide | `theta` | 49.13 | 28.39 | 0.87 | |
| wide, sparse (λ = 0.001) | `weights` | 44.56 | 22.46 | 0.84 | 3% |
| wide, sparse (λ = 0.001) | `theta` | 47.92 | 26.16 | 0.88 | 1% |

- **The bigger head helps fine-tuning**: 1.7 points SER tonal and 1.5 points
  tone error over the linear head. The comparison is across runs, so without
  an interval.
- **The sparse head costs half a point of that** and uses about 8 of its 256
  atoms per frame.
- **Theta does not profit.** On the wide head it is a point worse than on the
  linear one and 4.0 to 6.3 points SER behind fine-tuning; on the sparse head
  2.5 to 4.2 points behind. It was run at one learning rate here, the best
  one of the linear head, so it may be under-tuned. A Theta step took 4.5 s
  against 0.4 s.
- **Neither head changes how unified the tone readout is**: agreement stays
  at 0.84 to 0.88 for all six.
- A change that includes the wide head cannot be baked into the original
  checkpoint; `export.py` refuses it. The head adds 0.3 M parameters to a
  315 M model.

### The dial on the wide head

`--factor-weight ±3` with the wide head (dense, `N = 256`), `weights` at
0.003 and `theta` at 0.1, 400 steps. Agreement is measured on 60
test-speaker utterances. Unification is measured here on the six dev
utterances the regularizer itself uses, so it only says the regularizer
reached its target; on the linear head it carried over to test speakers.

| arm | λ | SER tonal | tone error | unification (dev) | agreement (test) |
|---|---:|---:|---:|---:|---:|
| `weights` | 0 | 44.07 | 21.75 | 0.61 | 0.85 |
| `weights` | +3 | 45.29 | 23.71 | 1.00 | 0.97 |
| `weights` | −3 | 44.92 | 22.90 | 0.00 | 0.77 |
| `theta` | 0 | 49.13 | 28.39 | 0.52 | 0.87 |
| `theta` | +3 | 49.01 | 27.98 | 1.00 | 0.95 |
| `theta` | −3 | 49.31 | 28.35 | 0.00 | 0.85 |

- **The dial works on the wide head too, in both arms**: agreement on unseen
  speakers rises to 0.95 to 0.97 when turned up. Turned down it falls to 0.77
  for `weights` and hardly moves for `theta` (0.85 from 0.87).
- **For fine-tuning it now costs something**: 1.2 points SER turned up and
  0.9 turned down, against under half a point on the linear head. The
  unified wide head (45.29) is no better than the plain linear one (45.76,
  different run).
- **For Theta it is free on this head** (within 0.2 points either way), and
  Theta stays 2.9 to 4.7 points behind fine-tuning turned up and 3.3 to 5.5
  turned down.
