"""Writes three toy GGUF files next to this script: base.gguf, variant.gguf with five known differences, and damaged.gguf,
one file of 12 layers with three damaged tensors, for the scan command.

blk.0.attn.weight  a rank-one change          blk.1.ffn.weight  one row rewritten
blk.2.attn.weight  small noise everywhere     blk.3.ffn.weight  same values, stored as Q8_0 instead of F32
tokenizer.chat_template  another text

In damaged.gguf: blk.3.ffn_down.weight is all zeros, blk.6.attn_output.weight was rounded to 3 bits, and
blk.8.ffn_down.weight has 6 of its 64 rows zeroed.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lwkit import gguf_io


def main(folder=HERE):
    rng = np.random.default_rng(0)
    base = {'token_embd.weight': (rng.normal(0, 1, (16, 64)), 'F32')}
    for i in range(4):
        base[f'blk.{i}.attn.weight'] = (rng.normal(0, 0.1, (64, 64)), 'Q8_0' if i == 1 else 'F32')
        base[f'blk.{i}.ffn.weight'] = (rng.normal(0, 0.1, (64, 64)), 'F32')
    base['output.weight'] = (rng.normal(0, 1, (16, 64)), 'F32')

    variant = dict(base)
    w = base['blk.0.attn.weight'][0]
    variant['blk.0.attn.weight'] = (w + 0.02 * np.outer(rng.normal(size=64), rng.normal(size=64)), 'F32')
    w = base['blk.1.ffn.weight'][0].copy()
    w[7] = rng.normal(0, 0.1, 64)
    variant['blk.1.ffn.weight'] = (w, 'F32')
    w = base['blk.2.attn.weight'][0]
    variant['blk.2.attn.weight'] = (w + rng.normal(0, 0.001, w.shape), 'F32')
    variant['blk.3.ffn.weight'] = (base['blk.3.ffn.weight'][0], 'Q8_0')

    for name, tensors, template in (('base', base, 'User: {q}'), ('variant', variant, 'Question: {q}')):
        print('wrote', gguf_io.write_gguf(os.path.join(folder, name + '.gguf'), tensors,
                                          {'general.name': 'example', 'tokenizer.chat_template': template}))

    damaged = {'token_embd.weight': (rng.normal(0, 1, (16, 96)), 'F32')}
    for i in range(12):
        damaged[f'blk.{i}.attn_norm.weight'] = (np.ones(96), 'F32')
        for kind in ('attn_output', 'ffn_down', 'ffn_up'):
            damaged[f'blk.{i}.{kind}.weight'] = (rng.normal(0, 0.1, (64, 96)), 'Q8_0')
    damaged['blk.3.ffn_down.weight'][0][:] = 0
    damaged['blk.8.ffn_down.weight'][0][10:16] = 0
    w = damaged['blk.6.attn_output.weight'][0].reshape(-1, 32)
    step = np.abs(w).max(1, keepdims=True) / 3              # 3 bits: 7 values, from -3 to 3
    w[:] = np.round(w / step) * step
    print('wrote', gguf_io.write_gguf(os.path.join(folder, 'damaged.gguf'), damaged, {'general.name': 'damaged example'}))


if __name__ == '__main__':
    main()
