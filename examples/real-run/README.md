# The real runs

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../../README.md#about-the-method)*

One comparison and three scans on real files, made on 27 December 2026 with the code of this repository. The [main README](../../README.md#result-on-real-files) has the results and their limits.

| File | What it is |
| --- | --- |
| `commands.sh` | The four commands, with neutral paths. |
| `compare.txt`, `compare.json`, `compare.html` | Qwen3-4B Q4_K_M against an abliterated copy: terminal output, full report, and the report as a page. |
| `plan.json` | The list of tensors of that comparison whose bytes can be exchanged. |
| `scan-qwen3-4b.*` | Scan of the plain Qwen3-4B conversion. |
| `scan-qwen3-4b-heretic.*` | Scan of the abliterated copy. |
| `scan-qwen4-35b-a3b.*` | Scan of Qwen4-35B-A3B Q8_0, a model in three parts. |

To read a page, download it and open it in a browser.

The model files:

| Name in the reports | From |
| --- | --- |
| `Qwen3-4B.Q4_K_M.gguf` | [`mradermacher/Qwen3-4B-GGUF`](https://huggingface.co/mradermacher/Qwen3-4B-GGUF) |
| `qwen3-4b-heretic-Q4_K_M.gguf` | [`DreamFast/qwen3-4b-heretic`](https://huggingface.co/DreamFast/qwen3-4b-heretic), folder `gguf` |
| `Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf` and the two other parts | [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), a Q8_0 conversion of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |

Machine: an AMD Strix Halo mini PC with Ubuntu, Python 3.14, numpy 2.3. CPU only, at low priority, limited to 4 threads.
