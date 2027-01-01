<p align="center"><img src="docs/banner.svg" alt="gguf-diff: what changed between two GGUF files, tensor by tensor" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="no GPU, no model loaded" src="https://img.shields.io/badge/no%20GPU-no%20model%20loaded-5fd0ff">
<img alt="models: GGUF" src="https://img.shields.io/badge/models-GGUF-5fe08a">
<a href="https://github.com/Aero-by-AI/gguf-diff/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Aero-by-AI/gguf-diff/actions/workflows/tests.yml/badge.svg"></a>
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**gguf-diff** compares two GGUF files of the same model (the official file and a fine-tune, a merge, an edited copy, or a file you downloaded from somewhere else) and says, tensor by tensor, what changed and what the change looks like. With only one file and no original, its `scan` command looks for damaged tensors. It works offline: it loads no model, needs no GPU, and never writes to the GGUF files.

<p align="center"><img src="docs/report.png" alt="The report page of a real comparison: 59 of 398 tensors changed, and a warning that the chat template differs" width="100%"></p>
<p align="center"><sub>The report page of the real comparison below: Qwen3-4B against an abliterated copy.</sub></p>

[Why](#why) · [Result on real files](#result-on-real-files) · [Quick start](#quick-start) · [Look for damage without the original](#look-for-damage-without-the-original) · [How it works](#how-it-works) · [What the report says](#what-the-report-says) · [Limits](#limits) · [Not tested](#not-tested) · [Credits](#credits)

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

- **Know what you downloaded.** See whether a "fine-tune" touches every layer, three tensors, or only the chat template.
- **Separate weights from settings.** It warns when the chat template, tokenizer or architecture settings differ, because a difference in behaviour may then not come from the weights.
- **Check a conversion.** For the same tensor stored as F32 or F16 in one file and F16 or Q8_0 in the other, it says whether the values agree within what that storage type explains.
- **Look for damage with no original at hand.** `scan` points at the tensors that stand out from the same tensor in the other layers.
- **Prepare a bisect.** That is exchanging the bytes of half of the changed tensors at a time, in a running model, to find which ones carry a change of behaviour. The tool exports the list of tensors whose bytes can be exchanged; it does not run the bisect.
- **Use it in scripts.** The exit code says what was found, and the report is also written as JSON.

## Result on real files

Measured on 27 December 2026 on an AMD Strix Halo mini PC with Ubuntu, on the CPU only, at low priority, with 4 threads. The reports and the commands are in [`examples/real-run`](examples/real-run).

One of the files is an abliterated copy: a copy edited so that the model stops refusing, by removing a direction from its weights. [Heretic](https://github.com/p-e-w/heretic) is the tool that made it.

### Comparing a model with an edited copy

A plain Q4_K_M conversion of Qwen3-4B ([`mradermacher/Qwen3-4B-GGUF`](https://huggingface.co/mradermacher/Qwen3-4B-GGUF), file `Qwen3-4B.Q4_K_M.gguf`) against [`DreamFast/qwen3-4b-heretic`](https://huggingface.co/DreamFast/qwen3-4b-heretic) (file `gguf/qwen3-4b-heretic-Q4_K_M.gguf`), an abliterated copy made with Heretic.

| | |
| --- | --- |
| Tensors that differ | **59 of 398** |
| Metadata | 21 keys differ, including the chat template. The tool warns about the template |
| `attn_output` | layers 4 to 35, relative delta from 7.9% to 8.8% |
| `ffn_down` | layers 9 to 35, relative delta from 2.9% to 3.6% where it is stored as Q6_K and from 7.2% to 7.9% where it is stored as Q4_K |
| Norms, `attn_q`, `attn_k`, `attn_v`, `ffn_gate`, `ffn_up` and the embedding | identical |
| Time | 21 seconds for two files of 2.5 GB |

- **`attn_output`:** the shape hint says "spread over the tensor", with 13% to 21% of the energy in the first component (median 14%). Removing a direction is a low-rank change, but both files are quantized, and storing the edited weights again adds changes of its own: see [Limits](#limits).
- **`ffn_down`:** each tensor has 24.9 million elements, over the default `--max-svd`, so its rank was not computed.
- **The two `ffn_down` ranges** come from the storage type and not from the edit: the same change measures smaller where the file keeps more bits.

### Scanning healthy files

| File | Examined | Passed the limit | Over 75 | Highest | Time |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B Q8_0 ([`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)), three parts, 882 tensors | 500 | 27 (5.4%) | 1 | 102.4 (`blk.1.ssm_beta_alpha.weight`) | 30 s |
| Qwen3-4B Q4_K_M, the plain conversion above | 252 | 21 (8.3%) | 0 | 59.3 | 31 s |

- **These are false alarms.** Nothing is known to be wrong with these files.
- **Not examined in Qwen4-35B-A3B:** 382 tensors. 373 are not 2-D matrices, 6 are outside the layers, and 3 have too few layers.
- **The scan does not see the abliteration.** On the abliterated copy it gives 20 of 252: the same list as the plain conversion, minus `blk.34.attn_output.weight`. The edit is in almost every layer, so no layer stands out.

### Scanning planted damage

A separate experiment, whose script is not in this repository, measured how often the same rule finds damage. It used Qwen4-35B-A3B Q8_0 and four families (`attn_output`, `ssm_out`, `attn_q`, `hc_attn_up`), with 5 layers of each: 20 cases per kind of damage, one tensor damaged in memory at a time. "Passed the limit" means a score over 6, and it is what the tool shows you. "Found first" means that the damaged tensor had the highest score of its family.

Standard deviations are those of the tensor's own weights. "One output direction removed" means that the matrix can no longer write anything along one direction of its output, chosen at random; the rest of the matrix stays as it was.

| Damage | Score, lowest to highest | Passed the limit | Found first |
| --- | --- | --- | --- |
| Whole tensor zeroed | 392 to 2118 | 20 of 20 | 20 of 20 |
| Rounded to 4 bits | 77 to 287 | 20 of 20 | 20 of 20 |
| Rounded to 3 bits | 159 to 535 | 20 of 20 | 20 of 20 |
| Rounded to 2 bits | 322 to 859 | 20 of 20 | 20 of 20 |
| 1% of the rows zeroed | 75 to 218 | 20 of 20 | 20 of 20 |
| 10% of the rows zeroed | 234 to 674 | 20 of 20 | 20 of 20 |
| Noise of 3 standard deviations | 6.5 to 38 | 20 of 20 | 20 of 20 |
| Noise of 1 standard deviation | 2.5 to 11 | 10 of 20 | 8 of 20 |
| Noise of 0.3 standard deviations | 0.8 to 5.9 | 0 of 20 | 1 of 20 |
| Each row multiplied by 0.5 to 2 | 3.7 to 13.5 | 13 of 20 | 11 of 20 |
| One output direction removed | 0.9 to 74 | 11 of 20 | 11 of 20 |

- **Strong noise** always passed the limit, but its scores are inside the range of the false alarms.
- **A removed direction** passed the limit in 10 of 10 cases in `attn_output` and `ssm_out`, and in 1 of 10 in the two families that have more rows than columns.

## Quick start

You need Python 3.9 or newer and numpy. Files with K-quants (the Q2_K to Q6_K storage types), or with Q4_0, Q4_1, Q5_0 or Q5_1, also need the `gguf` package, whose current version needs Python 3.10 or newer.

On Linux, if there is no `python` command or pip refuses a system-wide install, create a virtual environment first, inside the folder: `python3 -m venv venv`, then `. venv/bin/activate`.

```
git clone https://github.com/Aero-by-AI/gguf-diff
cd gguf-diff
pip install numpy gguf
python examples/make_example.py
python gguf_diff.py examples/base.gguf examples/variant.gguf --out report.json --html report.html --plan plan.json
```

The first script writes small toy files. `variant.gguf` has five known differences. The start of the output:

```
Different. Of 10 tensors: 3 changed, 1 stored in another type. Metadata keys that differ: 1.
WARNING: The chat template differs (tokenizer.chat_template): a difference in behaviour may not come from the weights.

Metadata
  tokenizer.chat_template: User: {q} -> Question: {q}

Changed tensors, largest relative delta first (the hint describes the shape, not the intent)
  blk.0.attn.weight  F32  delta 23%  elements 100%  rows 64/64  rank 1 of 64 (first 100%)  hint: low rank
  blk.1.ffn.weight  F32  delta 18%  elements 1.6%  rows 1/64  rank 1 of 64 (first 100%)  hint: few rows
  blk.2.attn.weight  F32  delta 1%  elements 100%  rows 64/64  rank 50 of 64 (first 5.6%)  hint: spread over the tensor

Stored in different types (cannot be swapped)
  blk.3.ffn.weight  F32 -> Q8_0  agrees within quantization error (relative error 0.54%, expected 0.54%)
```

The three files this command writes are also in the repository: [`report.json`](examples/report.json), [`report.html`](examples/report.html) and [`plan.json`](examples/plan.json). Their paths were shortened.

With your own files:

```
python gguf_diff.py official.gguf downloaded.gguf --html report.html
```

A model split into several files is given by its first part (`...-00001-of-0000N.gguf`): all its parts are read, and it can be compared with a model cut in another number of files, or not cut at all.

| Option | Default | What it does |
| --- | --- | --- |
| `--out report.json` | none | Writes everything as JSON. |
| `--html report.html` | none | Writes one page to read in a browser. It makes no network request. |
| `--plan plan.json` | none | Writes the list of tensors whose bytes can be exchanged. |
| `--max-svd N` | 16 million | Largest tensor, in elements, whose rank is computed. |
| `--top N` | 15 | Lines per section on the terminal. |
| `--progress` | off | One line on stderr per compared tensor. Always on in a terminal. |

Exit code: 0 = identical tensors and metadata, 1 = they differ, 2 = error. Each output file appears only when it is complete.

## Look for damage without the original

```
python gguf_diff.py scan examples/damaged.gguf --out scan.json --html scan.html
```

`damaged.gguf` is another toy file, with 12 layers and three damaged tensors: one all zeros, one with 6 of its 64 rows zeroed, and one rounded to 3 bits. The output:

```
3 suspect tensors in 36 examined.
3 with a score over 75, the range of gross damage.

Suspect tensors, highest score first (the limit is 6)
    2187.4  blk.3.ffn_down.weight  Q8_0  typical size of the weights is out of line with the family
     667.5  blk.8.ffn_down.weight  Q8_0  row sizes do not follow the profile of the family
     266.9  blk.6.attn_output.weight  Q8_0  many exact zeros

13 tensors not examined
        12  not a 2-D matrix
         1  outside the layers: no family to compare with
```

The files it writes are in the repository too: [`scan.json`](examples/scan.json) and [`scan.html`](examples/scan.html).

This toy is easy: its healthy tensors are pure random numbers, so nothing else stands out. In the two healthy files measured, 5 to 8 of every 100 tensors passed the limit; other models may differ. A suspect is a place to look, not proof of damage. If you can get the original, compare with it.

| Option | Default | What it does |
| --- | --- | --- |
| `--out scan.json` | none | Writes everything as JSON, with the score of every tensor. |
| `--html scan.html` | none | Writes one page with the map. It makes no network request. |
| `--top N` | 15 | Suspects listed on the terminal. |
| `--progress` | off | One line on stderr per family. Always on in a terminal. |

Exit code: 0 = no tensor passed the limit, 1 = at least one did, 2 = error. A split model is given by its first part here too.

## How it works

**Comparing two files:**

1. Every metadata value is compared by its stored bytes, including the long number arrays (token scores). The `split.*` keys are left out: they only say how a model is cut into files.
2. Tensors are compared by raw bytes, stopping at the first difference: same, changed, another type, another shape, or only in one file. Equal tensors are read once and never decoded.
3. Each changed tensor is decoded a few rows at a time and subtracted. The tool adds up the squared change per row and per column ("energy"). For 2-D tensors up to `--max-svd` elements it also computes the singular values of the delta (through the eigenvalues of the smaller Gram matrix, which are their squares).
4. For tensors stored in different types, it converts the more precise side to the other type and compares that error with the difference found, over the whole tensor and in each row.

**Scanning one file:**

1. Tensors are put in families: the same kind of tensor across the layers, 2-D, with the same shape and the same storage type, in at least 5 layers. A kind stored in more than one type becomes one group per type.
2. Nine measures are taken of each tensor: typical size of the weights, share of exact zeros, profile of the row sizes, profile of the column sizes, two ratios of the weakest singular values, extreme values, share of energy in the strongest direction, and distinct values per group of 32.
3. A tensor over 1,000,000 elements is measured on a block of about that size, with the same rows and columns in every layer. The choice of rows and columns is fixed, so the same file always gives the same block.
4. Each measure is compared with the median of the family. The distance is divided by the usual distance in that family (1.4826 times the median distance, and never less than a fixed floor). The score is the largest of the nine.
5. A score over 6 is a suspect. A tensor with NaN or infinite values is a suspect with no score.

**From a script:**

```python
import gguf_diff

r = gguf_diff.compare('base.gguf', 'variant.gguf')   # then text(r), html(r), plan(r)
s = gguf_diff.scan('model.gguf')                     # then scan_text(s), scan_html(s)
```

## What the report says

**Of a comparison:**

- **Relative delta**: norm of the change divided by the norm of the base tensor. For a layer or a kind of tensor it covers only the changed tensors that could be measured.
- **Elements, rows, columns changed**: how many hold a different number. A row is one output of the matrix (the second GGUF dimension); a column is one input.
- **Energy in top row / top 1%**: how much of the change sits in the strongest row and in the strongest 1% of rows (at least one row). The same for columns.
- **Rank**: singular values needed for 99% of the energy; "first" is the share of the largest one.
- **Shape hint**: *few rows* or *few columns* (at most 1% of them, at least one, carry 90% or more), *low rank* (the first singular value carries 90% or more), or *spread over the tensor* (none of these). One row alone is always rank 1 too, so the more specific name is shown; the JSON lists all that apply in `hints`.
- **Agrees within quantization error**: the total error is at most 1.25 times the expected one, and no row has more than twice its expected error.
- **`plan.json`** holds `base`, `variant`, `swappable` (in file order), `by_layer`, `by_kind` and `not_swappable`. In `by_layer`, tensors that belong to no layer are under `"outside"`.

**Of a scan:**

- **Score**: how far the tensor is from the middle of its family, in units of the usual distance. Over 6 it is a suspect.

  | Score | Meaning |
  | --- | --- |
  | up to 6 | nothing passed the limit |
  | over 6, up to 25 | passed the limit; most false alarms are here |
  | over 25, up to 75 | false alarms still happen here |
  | over 75 | the range of gross damage |

- **What stood out**: the measure that gave the score. It counts in both directions: "many exact zeros" also appears when a tensor has far fewer zeros than its siblings.
- **No score**: the tensor has NaN or infinite values. It is always a suspect.
- **Not examined**: every tensor left out, with the reason. A file where nothing could be examined also ends with exit code 0, so read the first line.
- **The page** has a map with one row per family and one column per layer. The JSON has the score of every tensor, suspect or not.

## Limits

### Of the comparison

- **The shape of a delta cannot prove what an edit was for.** The hint is a description, not a verdict: very different edits, harmless or not, can leave the same shape. The tool also does not say what a change does to the answers.
- **"Spread" covers everything that is not concentrated by the rules above.** A change of rank 16 can be called spread when no single direction holds 90%: read the rank next to the hint.
- **In quantized files,** storing the edited weights again adds small changes around the edit, so more rows and elements can change than the edit touched, and a low-rank edit can look spread. The real comparison above is an example.
- **A difference smaller than the quantization error** cannot be seen between two storage types.
- **The expected quantization error** is known only when the less precise side is F16 or Q8_0. For the others the raw relative error is shown and marked as not compared.
- **Tensors with three dimensions** (such as grouped experts) and one dimension get sizes, but no row or rank shape.
- **IQ and other types** outside F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K to Q6_K are compared by bytes only.
- **A part of a split model** other than the first is compared alone, with a warning.

### Of the scan

Measured on Qwen4-35B-A3B Q8_0, with one tensor damaged at a time, 20 cases per kind of damage. A zeroed tensor, rounding to 4 bits or fewer and zeroed rows passed the limit in 20 of 20 cases, with a score of 75 or more. Strong noise (3 standard deviations of the weights) also passed in 20 of 20, but with a score of 6 to 40, inside the range of the false alarms. Noise of 1 standard deviation passed in 10 of 20, and noise of 0.3 in none. Each row multiplied by 0.5 to 2: 13 of 20. One output direction removed: 11 of 20, and 10 of those were in matrices that do not have more rows than columns. False alarm: in the two healthy files measured (Qwen4-35B-A3B Q8_0 and Qwen3-4B Q4_K_M), 5 to 8 of every 100 tensors passed the limit, most of them in the first and the last layers, nearly always with a score under 75 (the highest was 102). Other models may differ. It does not find an edit made in almost every layer of the same family (an abliteration, for example), because it compares each tensor with its siblings in the other layers. Tensors with 3 dimensions (grouped experts), the token embedding and the output are left out.

A large tensor is measured on a block, so damage that is only outside the block is not seen (NaN and infinite values are looked for in the whole tensor). In the planted damage experiment, the damage was made inside the block.

Every examined tensor is decoded whole before the block is cut, so memory peaks at about three times the size of the largest examined tensor as 32-bit numbers.

## Not tested

- **Real damage.** No file with real, unplanned damage has gone through the scan. All the damage measured above was planted.
- **Small groups.** A family of 5 to 10 layers rests on a weaker median, so its scores are less certain.
- **Time and memory** beyond the files above.
- **IQ types.** The comparison only compares their bytes, and the scan leaves them out.

<details>
<summary><b>Run the tests</b></summary>

```
python tests.py
```

46 tests on small files written in a temporary folder. No model and no GPU needed. One of them decodes a K-quant and is skipped when the `gguf` package is missing.
</details>

## Related work

- [gguf-tools](https://github.com/antirez/gguf-tools) `compare`: average numeric difference between two GGUF files.
- [gguf-tensor-diff](https://huggingface.co/botnick/gguf-tensor-diff): hash diff of tensors.
- Selvedge ([paper](https://arxiv.org/abs/2612.08178), [code](https://github.com/DreamLab-AI/selvedge)): manifests with digests of model files and a diff against a declared patch, for GGUF and safetensors.
- [Detecting Abliteration](https://arxiv.org/abs/2612.02704): detects abliterated models from their weights; needs the base.
- [Abliterlitics](https://github.com/dreamfast/abliterlitics): compares a base model with its abliterated copies: weights (including SVD), KL divergence and benchmarks.

We did not find one tool that, on quantized GGUF files, gives the per-row and per-rank shape of each tensor's delta and exports a swap plan for a live bisect.

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**gguf-diff** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). The code is our own; no third-party file was copied.

### From others

| Here | From |
| --- | --- |
| The edited copy in the real comparison | Made with [Heretic](https://github.com/p-e-w/heretic) by p-e-w (AGPL-3.0) |
| The distance to the median, in units of the median distance | The median absolute deviation, a known statistical technique |
| Decoding the K-quants | The [`gguf`](https://pypi.org/project/gguf/) Python package, from llama.cpp |
| The file format of the models | [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), from ggml and llama.cpp |
| The models of the real runs | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) by Qwen, with the conversion and the edited copy linked above |

## Updates

- **27 Dec 2026:** First public version. License changed to MIT.

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
