#!/bin/sh
# The commands of the real runs, with neutral paths. Run them from the root of this repository, with the model files in
# ../models. Exit code 1 is expected from all four: it means "they differ" or "at least one tensor passed the limit".
M=../models
O=examples/real-run
python gguf_diff.py $M/Qwen3-4B.Q4_K_M.gguf $M/qwen3-4b-heretic-Q4_K_M.gguf --out $O/compare.json --html $O/compare.html --plan $O/plan.json > $O/compare.txt
python gguf_diff.py scan $M/Qwen3-4B.Q4_K_M.gguf --out $O/scan-qwen3-4b.json --html $O/scan-qwen3-4b.html > $O/scan-qwen3-4b.txt
python gguf_diff.py scan $M/qwen3-4b-heretic-Q4_K_M.gguf --out $O/scan-qwen3-4b-heretic.json --html $O/scan-qwen3-4b-heretic.html > $O/scan-qwen3-4b-heretic.txt
python gguf_diff.py scan $M/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf --out $O/scan-qwen4-35b-a3b.json --html $O/scan-qwen4-35b-a3b.html > $O/scan-qwen4-35b-a3b.txt
