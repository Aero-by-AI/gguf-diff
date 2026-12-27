"""Tests of gguf-diff. No model, no GPU, no root: python tests.py"""
import contextlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_diff as gd
from lwkit import gguf_io

A, B, Q, OUT = 'blk.0.attn.weight', 'blk.0.ffn.weight', 'blk.1.ffn.weight', 'output.weight'


def read(path):
    with open(path, 'rb') as f:
        return f.read()


class Diff(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.rng = np.random.default_rng(3)
        self.t = {A: (self.rng.normal(0, 1, (200, 96)), 'F32'), B: (self.rng.normal(0, 1, (200, 96)), 'F32'),
                  Q: (self.rng.normal(0, 1, (128, 64)), 'Q8_0'), 'blk.1.norm.weight': (np.ones(64), 'F32'),
                  OUT: (self.rng.normal(0, 1, (16, 64)), 'F16')}
        self.meta = {'tokenizer.chat_template': 'x' * 100, 'toy.depth': 2}
        self.base = self.write('base', self.t)

    def path(self, name):
        return os.path.join(self.d, name)

    def write(self, name, tensors, meta=None):
        return gguf_io.write_gguf(self.path(name + '.gguf'), tensors, dict(self.meta, **(meta or {})))

    def edited(self, name, x, tn='F32', **kw):
        """Compares the base with a copy in which one tensor is replaced; returns the report and that tensor's row."""
        r = gd.compare(self.base, self.write('variant', dict(self.t, **{name: (x, tn)})), **kw)
        rows = {t['name']: t for t in r['tensors']}
        self.assertEqual([n for n, t in rows.items() if t['status'] != 'same'], [name])
        return r, rows[name]

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gd.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_identical(self):
        code, out, _ = self.cli(self.base, self.write('copy', self.t))
        self.assertEqual(code, 0)
        self.assertIn('Identical', out)
        r = gd.compare(self.base, self.path('copy.gguf'))
        self.assertEqual(r['counts'], {'same': 5})
        self.assertEqual(gd.plan(r)['swappable'], [])

    def test_rank_one_edit(self):
        u, v = self.rng.normal(size=200), self.rng.normal(size=96)
        w = self.t[A][0].astype(np.float32)
        r, t = self.edited(A, w + 0.1 * np.outer(u, v))
        m = t['change']
        self.assertEqual((t['status'], m['rank'], m['hint']), ('changed', 1, 'low rank'))
        self.assertGreater(m['first_share'], 0.999)
        self.assertAlmostEqual(m['relative'], 0.1 * np.linalg.norm(u) * np.linalg.norm(v) / np.linalg.norm(w), places=5)
        self.assertAlmostEqual(m['largest'], 0.1 * np.abs(np.outer(u, v)).max(), places=5)
        layer0 = [g for g in r['by_layer'] if g['group'] == 0][0]
        self.assertEqual((layer0['tensors'], layer0['changed']), (2, 1))
        self.assertAlmostEqual(layer0['relative'], m['relative'])
        self.assertEqual([g['group'] for g in r['by_layer']], [0, 1, 'outside'])
        self.assertEqual([g['group'] for g in r['by_kind'] if g['changed']], ['attn.weight'])

    def test_rank_matches_svd(self):
        d = self.rng.normal(size=(60, 5)) @ self.rng.normal(size=(5, 40)) + self.rng.normal(0, 0.01, (60, 40))
        for x in (d, d.T, d * 1e-20):
            s = np.linalg.svd(d, compute_uv=False) ** 2
            rank, first = gd.rank_of(x)
            self.assertEqual(rank, int((np.cumsum(s) / s.sum() < 0.99).sum()) + 1)
            self.assertAlmostEqual(first, s[0] / s.sum())

    def test_one_row_and_one_column(self):
        w = self.t[A][0].copy()
        w[17] = self.rng.normal(size=96)
        m = self.edited(A, w)[1]['change']
        self.assertEqual((m['rows'], m['rows_changed'], m['hint'], m['top_row']), (200, 1, 'few rows', 1.0))
        self.assertAlmostEqual(m['elements_changed'], 1 / 200)
        w = self.t[A][0].copy()
        w[:, 5] += 1
        m = self.edited(A, w)[1]['change']
        self.assertEqual((m['cols_changed'], m['hint']), (1, 'few columns'))

    def test_noise_is_spread(self):
        m = self.edited(A, self.t[A][0] + self.rng.normal(0, 0.01, (200, 96)))[1]['change']
        self.assertEqual(m['hint'], 'spread over the tensor')
        self.assertGreater(m['rank'], 70)
        self.assertEqual(m['rows_changed'], 200)

    def test_too_large_for_rank(self):
        m = self.edited(A, self.t[A][0] + self.rng.normal(0, 0.01, (200, 96)), max_svd=1000)[1]['change']
        self.assertIsNone(m['rank'])
        self.assertIn('rank not computed (too large)', m['hint'])
        self.assertNotIn('spread', m['hint'])

    def test_small_chunks_give_the_same_numbers(self):
        x = self.t[Q][0] + self.rng.normal(0, 0.1, (128, 64))
        whole = self.edited(Q, x, 'Q8_0')[1]['change']
        with mock.patch.object(gd, 'CHUNK', 64 * 7):
            parts = self.edited(Q, x, 'Q8_0')[1]['change']
        self.assertEqual(whole.keys(), parts.keys())
        for k in ('relative', 'top_row', 'first_share'):
            self.assertAlmostEqual(whole.pop(k), parts.pop(k))
        self.assertEqual({k: whole[k] for k in ('rank', 'rows_changed', 'hint', 'largest', 'elements_changed')},
                         {k: parts[k] for k in ('rank', 'rows_changed', 'hint', 'largest', 'elements_changed')})

    def test_same_values_in_another_type(self):
        for tn in ('Q8_0', 'F16'):
            r, t = self.edited(A, self.t[A][0], tn)
            self.assertEqual((t['status'], t['change']['agreement']), ('type_differs', gd.AGREES))
            self.assertGreater(t['change']['expected'], 0)
            p = gd.plan(r)
            self.assertEqual((p['swappable'], p['not_swappable']), ([], [{'name': A, 'status': 'type_differs'}]))
        # the other way round: the base is the quantized side
        r = gd.compare(self.path('variant.gguf'), self.base)
        self.assertEqual([t['change']['agreement'] for t in r['tensors'] if t['status'] == 'type_differs'], [gd.AGREES])

    def test_another_type_and_one_row_edited(self):
        w = self.t[A][0].copy()
        w[3] *= 1.1                                      # 1 row of 200: small in the average, large in its row
        t = self.edited(A, w, 'Q8_0')[1]
        self.assertEqual(t['change']['agreement'], gd.EXCEEDS)

    def test_quantized_edit_is_swappable(self):
        w = self.t[Q][0].copy()
        w[10:13, :32] *= -1                              # three blocks of 32
        r, t = self.edited(Q, w, 'Q8_0')
        self.assertEqual((t['status'], t['swappable'], t['change']['rows_changed']), ('changed', True, 3))
        self.assertEqual(gd.plan(r)['swappable'], [Q])

    def test_only_in_one_file(self):
        v = {n: t for n, t in self.t.items() if n != B}
        v['blk.1.extra.weight'] = (np.ones(32), 'F32')
        v[OUT] = (np.ones((8, 64)), 'F16')
        r = gd.compare(self.base, self.write('variant', v))
        self.assertEqual({t['name']: t['status'] for t in r['tensors'] if t['status'] != 'same'},
                         {B: 'only_in_base', 'blk.1.extra.weight': 'only_in_variant', OUT: 'shape_differs'})
        self.assertEqual(gd.plan(r)['swappable'], [])

    def test_metadata(self):
        v = self.write('variant', self.t, {'tokenizer.chat_template': 'y' * 100, 'toy.depth': 3, 'general.note': 'hi'})
        r = gd.compare(self.base, v)
        self.assertEqual(r['counts'], {'same': 5})
        rows = {m['key']: m for m in r['metadata']}
        self.assertEqual(set(rows), {'tokenizer.chat_template', 'toy.depth', 'general.note'})
        self.assertEqual((rows['toy.depth']['base'], rows['toy.depth']['variant']), (2, 3))
        self.assertEqual(rows['general.note']['status'], 'only_in_variant')
        self.assertTrue(any('chat template' in w for w in r['warnings']))
        self.assertTrue(any('architecture' in w for w in r['warnings']))
        self.assertFalse(any('tokenizer differs' in w for w in r['warnings']))
        code, out, _ = self.cli(self.base, v)
        self.assertEqual(code, 1)
        self.assertNotIn('yyyy', out)
        self.assertIn('WARNING: The chat template differs', out)

    def split(self, name, tensors, n=2, meta=None):
        """The same tensors in n files, cut the way llama.cpp names them. Returns the first part."""
        names = list(tensors)
        for i in range(n):
            part = {k: tensors[k] for k in names[i::n]}
            gguf_io.write_gguf(self.path(f'{name}-{i + 1:05d}-of-{n:05d}.gguf'), part, dict(self.meta if not i else {}, **{'split.no': i, 'split.count': n}, **(meta or {})))
        return self.path(f'{name}-00001-of-{n:05d}.gguf')

    def test_split_model_is_one_model(self):
        v = dict(self.t, **{Q: (self.t[Q][0] * 1.5, 'Q8_0')})
        one, two = self.split('one', self.t), self.split('two', v, 3)
        self.assertTrue(gd.compare(self.base, one)['identical'])         # how it is cut into files is not a difference
        r = gd.compare(one, two)
        self.assertEqual((r['counts'], gd.plan(r)['swappable'], r['warnings']), ({'same': 4, 'changed': 1}, [Q], []))
        self.assertTrue(any('one part' in w for w in gd.compare(one.replace('00001', '00002', 1), self.base)['warnings']))
        self.assertEqual(self.cli(one, self.base, '--out', one.replace('00001', '00002', 1))[0], 2)      # a part is an input too
        os.remove(one.replace('00001', '00002', 1))
        code, _, err = self.cli(one, two)
        self.assertEqual(code, 2)
        self.assertIn('missing', err)

    def test_progress_and_equal_tensors_are_not_decoded(self):
        v = self.write('variant', dict(self.t, **{B: (self.t[B][0] + 1, 'F32')}))
        seen, decoded, real = [], [], gd.measure
        with mock.patch.object(gd, 'measure', lambda ta, *a: decoded.append(ta['n']) or real(ta, *a)):
            gd.compare(self.base, v, progress=lambda *x: seen.append(x))
        self.assertEqual((decoded, [x[:2] for x in seen]), ([200 * 96], [(i + 1, 5) for i in range(5)]))
        self.assertEqual((seen[-1][2], sorted(seen)), (1, seen))
        err = self.cli(self.base, v, '--progress')[2]
        self.assertIn('5 of 5 tensors compared (100.0% of the bytes)', err)
        self.assertEqual(self.cli(self.base, v)[2], '')

    def test_nothing_is_left_half_written(self):
        out = self.path('r.json')
        with mock.patch.object(gd.os, 'replace', side_effect=OSError('stopped')):
            self.assertEqual(self.cli(self.base, self.base, '--out', out)[0], 2)
        self.assertFalse(os.path.exists(out))

    def test_an_input_that_ends_in_tmp_is_not_lost(self):
        """An output is first written under its name plus .tmp."""
        a = self.path('m.gguf.tmp')
        shutil.copy(self.base, a)
        for args in ((a, self.base), (self.base, a)):
            for option in ('--out', '--html', '--plan'):
                self.assertEqual(self.cli(*args, option, self.path('m.gguf'))[0], 2)
        self.assertEqual(self.cli(self.base, self.base, '--out', self.path('r'), '--html', self.path('r.tmp'))[0], 2)
        self.assertEqual(read(a), read(self.base))
        self.assertEqual(sorted(os.listdir(self.d)), ['base.gguf', 'm.gguf.tmp'])

    def test_change_inside_a_number_array(self):
        """The kit does not read number arrays such as token scores; this tool must still see them change."""
        def file(name, scores):
            key = b'tokenizer.ggml.scores'
            head = b'GGUF' + struct.pack('<IQQ', 3, 0, 1) + struct.pack('<Q', len(key)) + key
            with open(self.path(name), 'wb') as f:
                f.write((head + struct.pack('<IIQ3f', 9, 6, 3, *scores)).ljust(256, b'\0'))
            return self.path(name)
        r = gd.compare(file('a', (1, 2, 3)), file('b', (1, 2, 4)))
        self.assertEqual([m['key'] for m in r['metadata']], ['tokenizer.ggml.scores'])
        self.assertIn('tokenizer', r['warnings'][0])

    def test_outputs_and_plan(self):
        v = dict(self.t, **{OUT: (self.t[OUT][0] * 1.5, 'F16'), A: (self.t[A][0] * 1.5, 'F32'),
                            Q: (self.t[Q][0] * 1.5, 'Q8_0'), B: (self.t[B][0], 'Q8_0')})
        v = self.write('variant', v)
        before = [read(p) for p in (self.base, v)]
        out, page, plan = (self.path(n) for n in ('r.json', 'r.html', 'p.json'))
        code, _, _ = self.cli(self.base, v, '--out', out, '--html', page, '--plan', plan)
        self.assertEqual(code, 1)
        p = json.loads(read(plan))
        self.assertEqual(p, {'base': self.base, 'variant': v, 'swappable': [A, Q, OUT],
                             'by_layer': {'0': [A], '1': [Q], 'outside': [OUT]},
                             'by_kind': {'attn.weight': [A], 'ffn.weight': [Q], OUT: [OUT]},
                             'not_swappable': [{'name': B, 'status': 'type_differs'}]})
        self.assertEqual(json.loads(read(out))['counts'], {'changed': 3, 'type_differs': 1, 'same': 1})
        h = read(page).decode('utf-8')
        self.assertTrue(h.endswith('</html>') and A in h and gd.AGREES in h)
        self.assertEqual([read(q) for q in (self.base, v)], before)

    def test_errors_exit_2(self):
        with open(self.path('junk.gguf'), 'wb') as f:
            f.write(b'not a model')
        data = read(self.base)
        for name, size in (('cut_data', len(data) - 5000), ('cut_head', 60)):
            with open(self.path(name), 'wb') as f:
                f.write(data[:size])
        for other in ('junk.gguf', 'cut_data', 'cut_head', 'missing.gguf'):
            code, _, err = self.cli(self.base, self.path(other))
            self.assertEqual(code, 2, other)
            self.assertIn('error:', err)
        self.assertEqual(self.cli(self.base, self.base, '--out', self.base)[0], 2)      # never overwrite an input
        self.assertEqual(read(self.base), data)

    def test_nan_and_1d_are_reported(self):
        w = self.t[A][0].copy()
        w[0, 0] = np.nan
        r, t = self.edited(A, w)
        self.assertIn('NaN', t['change']['note'])
        gd.text(r), gd.html(r)
        r, t = self.edited('blk.1.norm.weight', np.full(64, 1.5))
        self.assertAlmostEqual(t['change']['relative'], 0.5)
        self.assertIn('not a 2-D matrix', t['change']['hint'])
        gd.text(r), gd.html(r)

    # ---------- K-quants: raw Q4_K blocks written by hand, one block of 144 bytes per 256 weights ----------

    def k_files(self):
        """3 blocks per file (432 bytes, so 16 bytes of padding follow); the variant has one block changed."""
        blocks = np.random.default_rng(9).integers(0, 255, (3, 144), dtype=np.uint8)
        blocks[:, :4] = np.frombuffer(np.array([0.01, 0.02], '<f2').tobytes(), 'u1')
        out, real = [], gguf_io.to_bytes
        for name in ('ka', 'kb'):
            with mock.patch.object(gguf_io, 'to_bytes', lambda tn, x: blocks.tobytes() if tn == 'Q4_K' else real(tn, x)):
                out.append(self.write(name, {A: (np.zeros((3, 256)), 'Q4_K')}))
            blocks[1, 20:] ^= 0x35
        return out

    def test_k_quant_without_the_package(self):
        a, b = self.k_files()
        with mock.patch.dict(sys.modules, {'gguf': None, 'gguf.quants': None}):
            r = gd.compare(a, b)
        t = r['tensors'][0]
        self.assertEqual((t['status'], t['swappable'], t['change']['measured']), ('changed', True, False))
        self.assertIn('pip install gguf', gd.text(r))
        gd.html(r)

    def test_padding_is_not_a_difference(self):
        a, _ = self.k_files()
        cut = self.path('cut.gguf')
        with open(cut, 'wb') as f:                       # some writers leave no padding after the last tensor
            f.write(read(a)[:-16])
        self.assertTrue(gd.compare(a, cut)['identical'])

    def test_k_quant_decoded(self):
        try:
            import gguf.quants  # noqa: F401
        except ImportError:
            self.skipTest('the gguf package is not installed')
        m = gd.compare(*self.k_files())['tensors'][0]['change']
        self.assertEqual((m['measured'], m['rows_changed'], m['hint']), (True, 1, 'few rows'))

    def test_example_runs(self):
        sys.path.insert(0, os.path.join(HERE, 'examples'))
        import make_example
        with contextlib.redirect_stdout(io.StringIO()):
            make_example.main(self.d)
        p = subprocess.run([sys.executable, os.path.join(HERE, 'gguf_diff.py'), self.path('base.gguf'), self.path('variant.gguf')],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stderr)
        for hint in ('low rank', 'few rows', 'spread over the tensor', gd.AGREES):
            self.assertIn(hint, p.stdout)


def independent(seed=0, rows=48, cols=96, n=9):
    """n unrelated matrices: the layers of a healthy family."""
    rng = np.random.default_rng(seed)
    return [rng.normal(0, .02, (rows, cols)).astype(np.float32) for _ in range(n)]


class Scan(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def path(self, name):
        return os.path.join(self.d, name)

    def file(self, mats, kinds='F32', extra=None, name='toy.gguf', meta=None):
        kinds = [kinds] * len(mats) if isinstance(kinds, str) else kinds
        t = {f'blk.{i}.attn_output.weight': x for i, x in enumerate(zip(mats, kinds))}
        return gguf_io.write_gguf(self.path(name), dict(t, **(extra or {})), meta)

    def damaged(self, layer=4, **kw):
        mats = independent()
        mats[layer] = np.zeros_like(mats[layer])
        return self.file(mats, **kw)

    def ranked(self, r):
        return sorted((x for f in r['families'] for x in f['layers']), key=lambda x: -(x['score'] or 1e9))

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gd.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_intact_family(self):
        r = gd.scan(self.file(independent()))
        self.assertEqual((r['examined'], r['flagged'], r['not_examined']), (9, 0, []))
        self.assertEqual((r['app'], r['mode'], r['rule']['flag_above'], r['rule']['seed'], r['families'][0]['family']),
                         ('gguf-diff', 'scan', 6, 1, 'attn_output'))

    def test_zeroed_tensor_is_first(self):
        r = gd.scan(self.damaged(kinds='Q8_0'))
        top = self.ranked(r)
        self.assertEqual((r['flagged'], top[0]['name'], top[0]['flagged']), (1, 'blk.4.attn_output.weight', True))
        self.assertGreater(top[0]['score'], 50)
        json.dumps(r, allow_nan=False)

    def test_scores_do_not_move(self):
        """The numbers this rule gave when its hit rate was measured. If they change, the measurements no longer apply."""
        mats = independent(2, 80, 128)
        mats[3] = mats[3] * 3
        mats[6][:8] = 0
        with mock.patch.object(gd, 'MAX_BLOCK', 4000):
            f = gd.scan(self.file(mats))['families'][0]
        self.assertEqual(f['block'], [50, 64])
        want = [(1.3142, 'strongest'), (1.28, 'strongest'), (2.0482, 'last_gap'), (52.9018, 'size'), (0.6949, 'size'), (0.7886, 'last_gap'),
                (762.2995, 'row_profile'), (1.7672, 'last_gap'), (3.4848, 'smallest')]
        self.assertEqual([x['feature'] for x in f['layers']], [w for _, w in want])
        np.testing.assert_allclose([x['score'] for x in f['layers']], [s for s, _ in want], rtol=2e-4)

    def test_the_numbers_of_the_rule(self):
        self.assertEqual(gd.FLOOR, {'size': 0.02, 'zeros': 0.001, 'row_profile': 0.02, 'col_profile': 0.02, 'last_gap': 0.05,
                                    'smallest': 0.05, 'tails': 0.02, 'strongest': 0.05, 'levels': 0.25})
        self.assertEqual((gd.FLAG, gd.STRONG, gd.GROSS, gd.MIN_LAYERS, gd.SEED, gd.MAX_BLOCK, gd.GROUP), (6, 25, 75, 5, 1, 1_000_000, 32))

    def test_distance_is_in_units_of_the_median_distance(self):
        """The same matrix at known sizes: only the size differs, and by more than its floor, so the score can be worked out by hand."""
        logs = np.array([0, .1, .2, .3, .4, .5, .6, .7, 5])
        f = gd.scan(self.file([independent()[0] * np.exp(x) for x in logs]))['families'][0]['layers']
        np.testing.assert_allclose([x['score'] for x in f], np.abs(logs - .4) / (1.4826 * .2), rtol=1e-3, atol=1e-3)
        self.assertEqual([x['feature'] for x in f if x['flagged']], ['size'])

    def test_measures_of_a_known_matrix(self):
        w = np.zeros((4, 32), np.float32)
        w[range(4), range(4)] = 1, .5, .25, 0                     # the singular values; the last one counts as 1e-7 of the first
        m = gd._measures(w)
        for name, want in (('last_gap', np.log(.25 / 1e-7)), ('smallest', np.log(.375 / 1e-7)), ('strongest', np.log(1 / 1.3125)),
                           ('size', np.log(1.3125 / 128) / 2), ('zeros', 125 / 128), ('levels', 7 / 4)):
            self.assertAlmostEqual(m[name], want, places=5, msg=name)

    def test_damaged_columns_and_rounding_are_named(self):
        mats = independent(7, 400, 96)
        mats[2] = mats[2] * np.where(np.arange(96) % 2, 1.18, .82)                   # columns resized, rows left alike
        x = gd.scan(self.file(mats))['families'][0]['layers']
        self.assertEqual([(y['layer'], y['feature']) for y in x if y['flagged']], [(2, 'col_profile')])
        mats = independent(7, 96, 96)
        mats[6] = (np.floor(mats[6] / .01) + .5) * .01                               # a coarse grid that has no zero
        x = gd.scan(self.file(mats))['families'][0]['layers']
        self.assertEqual([(y['layer'], y['feature']) for y in x if y['flagged']], [(6, 'levels')])

    def test_nan_outside_the_block_is_found(self):
        mats = independent(2, 80, 128)
        with mock.patch.object(gd, 'MAX_BLOCK', 4000):
            rows, cols = gd._block('attn_output', [128, 80])
            mats[5][min(set(range(80)) - set(rows)), min(set(range(128)) - set(cols))] = np.nan
            f = gd.scan(self.file(mats))['families'][0]
        self.assertEqual([(x['layer'], x['feature'], x['score']) for x in f['layers'] if x['flagged']], [(5, 'not_finite', None)])

    def test_bands_of_the_page(self):
        r = gd.scan(self.file(independent()))
        for x, s in zip(r['families'][0]['layers'], (6, 6.1, 25, 25.1, 75, 75.1)):
            x.update(score=s, flagged=s > 6)
        r['flagged'] = 5
        h = gd.scan_html(r)
        self.assertEqual([h.count(f'<i class="{c}" title=') for c in ('b0', 'b1', 'b2', 'b3')], [4, 2, 2, 1])
        self.assertIn('1 with a score over 75', gd.scan_text(r))

    def test_extreme_values_give_no_warnings(self):
        mats = independent()
        mats[3], mats[5] = mats[3] * 1e21, np.full_like(mats[5], 3e38)
        path = self.file(mats)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            json.dumps(gd.scan(path), allow_nan=False)

    def test_nan_is_reported_and_the_rest_is_still_examined(self):
        mats = independent()
        mats[2][3, 5], mats[6][0, 0] = np.nan, np.inf
        mats[7] = np.zeros_like(mats[7])
        r = gd.scan(self.file(mats))
        x = {x['layer']: x for x in r['families'][0]['layers']}
        self.assertEqual((r['examined'], r['flagged']), (9, 3))
        self.assertEqual([(x[k]['score'], x[k]['feature'], x[k]['flagged']) for k in (2, 6)], [(None, 'not_finite', True)] * 2)
        self.assertGreater(x[7]['score'], 50)
        json.dumps(r, allow_nan=False)
        self.assertIn('2 with invalid values (NaN or infinity) and no score.', gd.scan_text(r))
        self.assertIn('no score', gd.scan_html(r))
        for m in mats[:6]:                                        # too few healthy layers: the broken ones are still reported
            m[0, 0] = np.nan
        r = gd.scan(self.file(mats))
        self.assertEqual((r['examined'], r['flagged'], len(r['not_examined'])), (7, 7, 2))
        self.assertIn('only 2 usable layers', r['not_examined'][0]['why'])
        gd.scan_html(r)

    def test_every_tensor_is_examined_or_listed_with_the_reason(self):
        small = independent(3, n=4)
        extra = {f'blk.{i}.ffn_down_exps.weight': (np.ones((4, 8, 32), np.float32), 'F32') for i in range(9)}
        extra.update({f'blk.{i}.attn_norm.weight': (np.ones(32, np.float32), 'F32') for i in range(9)})
        extra.update({f'blk.{i}.few.weight': (m, 'F32') for i, m in enumerate(small)})
        extra.update({f'blk.{i}.attn_q.weight': (m if i else m[:32], 'F32') for i, m in enumerate(independent(4))})
        extra['output.weight'] = (small[0], 'F32')
        r = gd.scan(self.file(independent(), extra=extra))
        why = {x['name']: x['why'] for x in r['not_examined']}
        self.assertEqual([f['family'] for f in r['families']], ['attn_output', 'attn_q'])
        self.assertEqual((r['examined'], len(why)), (17, 18 + 4 + 1 + 1))
        for name, text in (('blk.3.ffn_down_exps.weight', '2-D'), ('blk.3.attn_norm.weight', '2-D'), ('blk.1.few.weight', 'only 4 usable'),
                           ('blk.0.attn_q.weight', 'shape differs'), ('output.weight', 'outside the layers')):
            self.assertIn(text, why[name])
        said = gd.scan_text(r)
        self.assertIn('24 tensors not examined\n        18  not a 2-D matrix\n         4  only 4 usable layers; 5 are needed', said)
        self.assertIn('blk.0.attn_q.weight: not examined, its shape differs', gd.scan_html(r))

    def test_few_layers_of_another_type_are_not_examined(self):
        r = gd.scan(self.file(independent(6, n=12), ['F16'] * 2 + ['Q8_0'] * 10))
        self.assertEqual((r['examined'], r['flagged'], [(f['family'], f['type']) for f in r['families']]), (10, 0, [('attn_output', 'Q8_0')]))
        self.assertEqual([(x['name'], x['why']) for x in r['not_examined']],
                         [(f'blk.{i}.attn_output.weight', 'only 2 layers of type F16 in this family; 5 are needed') for i in (0, 1)])

    def test_each_type_is_examined_on_its_own(self):
        kinds, mats = ['Q8_0', 'F16'] * 6, independent(6, n=12)
        r = gd.scan(self.file(mats, kinds))
        self.assertEqual((r['examined'], r['flagged'], r['not_examined']), (12, 0, []))
        self.assertEqual([(f['family'], f['type'], [x['layer'] for x in f['layers']]) for f in r['families']],
                         [('attn_output', 'Q8_0', [0, 2, 4, 6, 8, 10]), ('attn_output', 'F16', [1, 3, 5, 7, 9, 11])])
        mats[5] = np.zeros_like(mats[5])
        r = gd.scan(self.file(mats, kinds))
        self.assertEqual((r['flagged'], self.ranked(r)[0]['layer']), (1, 5))
        page = gd.scan_html(r)
        self.assertIn('attn_output · F16', page)                  # the type is in the label only when the kind was split
        self.assertNotIn('attn_output · ', gd.scan_html(gd.scan(self.file(independent()))))

    def test_split_model_and_command_line(self):
        t = {f'blk.{i}.attn_output.weight': (m * (i != 8), 'F32') for i, m in enumerate(independent())}
        names = list(t)
        a, b = (gguf_io.write_gguf(self.path(f'm-0000{i + 1}-of-00002.gguf'), {n: t[n] for n in names[i::2]}, {'split.count': 2}) for i in (0, 1))
        whole = gguf_io.write_gguf(self.path('whole.gguf'), t)
        out = self.path('scan.json')
        code, said, err = self.cli('scan', a, '--out', out, '--progress')
        r = json.loads(read(out))
        self.assertEqual((code, r['examined'], r['flagged'], r['files']), (1, 9, 1, [a, b]))
        self.assertEqual(r['families'], gd.scan(whole)['families'])                 # how it is cut into files changes nothing
        self.assertIn('0 of 9 tensors examined (0.0% of the bytes)\n9 of 9 tensors examined (100.0% of the bytes)', err)
        self.assertTrue(said.startswith('1 suspect tensor in 9 examined.\n1 with a score over 75, the range of gross damage.\n'), said)
        code, _, err = self.cli('scan', b)
        self.assertEqual(code, 2)
        self.assertIn('one part of a model split into 2 files. Give the first part', err)
        self.assertEqual(self.cli('scan', a, '--out', b)[0], 2)                     # a part is an input too
        os.remove(b)
        code, _, err = self.cli('scan', a)
        self.assertEqual(code, 2)
        self.assertIn('missing', err)

    def test_exit_codes_and_outputs(self):
        healthy, bad = self.file(independent(), name='healthy.gguf'), self.damaged(name='bad.gguf')
        code, said, err = self.cli('scan', healthy)
        self.assertEqual((code, said, err), (0, 'No suspect tensor in 9 examined.\n', ''))
        before, out, page = read(bad), self.path('r.json'), self.path('r.html')
        code, said, _ = self.cli('scan', bad, '--out', out, '--html', page)
        self.assertEqual(code, 1)
        self.assertRegex(said, r'\n +\d+\.\d  blk\.4\.attn_output\.weight  F32  \w+')
        r, h = json.loads(read(out)), read(page).decode('utf-8')
        self.assertEqual((r['flagged'], read(bad)), (1, before))
        self.assertTrue(h.endswith('</html>') and gd.SCAN_LIMITS in h and 'title="blk.4.attn_output.weight: score ' in h)
        self.assertEqual([h.count(f'<i class="{c}" title=') for c in ('b0', 'b1', 'b2', 'b3')], [8, 0, 0, 1])
        for x in ('<script', 'src=', 'href=', 'http', self.d):
            self.assertNotIn(x, h)
        self.assertEqual(sorted(os.listdir(self.d)), ['bad.gguf', 'healthy.gguf', 'r.html', 'r.json'])

    def test_top_limits_the_list(self):
        mats = independent()
        for i in (2, 5):
            mats[i] = np.zeros_like(mats[i])
        code, said, _ = self.cli('scan', self.file(mats), '--top', '1')
        self.assertEqual((code, said.count('attn_output')), (1, 1))
        self.assertIn('2 suspect tensors in 9 examined.', said)
        self.assertIn('... and 1 more', said)

    def test_errors_exit_2(self):
        with open(self.path('junk.gguf'), 'wb') as f:
            f.write(b'not a model')
        good = self.file(independent())
        data = read(good)
        with open(self.path('cut.gguf'), 'wb') as f:
            f.write(data[:-5000])
        for name in ('junk.gguf', 'cut.gguf', 'missing.gguf'):
            code, said, err = self.cli('scan', self.path(name), '--out', self.path('r.json'))
            self.assertEqual((code, said), (2, ''), name)
            self.assertIn('error:', err)
        for args in (('--out', good), ('--html', good), ('--out', self.path('r'), '--html', self.path('r'))):
            self.assertEqual(self.cli('scan', good, *args)[0], 2, args)
        late = self.path('m.gguf.tmp')                            # an output is first written under its name plus .tmp
        shutil.copy(good, late)
        for args in (('--out', self.path('m.gguf')), ('--html', self.path('m.gguf')), ('--out', self.path('r'), '--html', self.path('r.tmp'))):
            self.assertEqual(self.cli('scan', late, *args)[0], 2, args)
        self.assertEqual(read(late), data)
        with mock.patch.object(gd.os, 'replace', side_effect=OSError('stopped')):
            self.assertEqual(self.cli('scan', good, '--out', self.path('r.json'))[0], 2)
        self.assertFalse(os.path.exists(self.path('r.json')))
        self.assertEqual(read(good), data)

    def test_names_from_the_file_cannot_enter_the_page_as_html(self):
        r = gd.scan(self.file(independent(), extra={f'blk.{i}.<b>"MAP</p>.weight': (m, 'F32') for i, m in enumerate(independent(1))}))
        h = gd.scan_html(r)
        self.assertEqual((r['examined'], h.count('<b>'), h.count('class="map"')), (18, 0, 1))

    def test_k_quants_without_the_package(self):
        real = gguf_io.to_bytes
        with mock.patch.object(gguf_io, 'to_bytes', lambda tn, x: bytes(144 * 3) if tn == 'Q4_K' else real(tn, x)):
            path = self.file([np.zeros((3, 256))] * 6, 'Q4_K')
        with mock.patch.dict(sys.modules, {'gguf': None, 'gguf.quants': None}):
            r = gd.scan(path)
        self.assertEqual((r['examined'], len(r['not_examined'])), (0, 6))
        self.assertIn('No tensor in this file could be examined.', gd.scan_text(r))
        self.assertIn('pip install gguf', gd.scan_text(r))
        self.assertIn('pip install gguf', gd.scan_html(r))

    def test_example_runs(self):
        sys.path.insert(0, os.path.join(HERE, 'examples'))
        import make_example
        with contextlib.redirect_stdout(io.StringIO()):
            make_example.main(self.d)
        p = subprocess.run([sys.executable, os.path.join(HERE, 'gguf_diff.py'), 'scan', self.path('damaged.gguf')], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stderr)
        for name in ('blk.3.ffn_down.weight', 'blk.8.ffn_down.weight', 'blk.6.attn_output.weight'):
            self.assertIn(name, p.stdout)

    def test_two_files_are_still_compared(self):
        a, b = self.file(independent(), name='a.gguf'), self.damaged(name='b.gguf')
        out = self.path('r.json')
        code, said, _ = self.cli(a, b, '--out', out)
        self.assertEqual((code, json.loads(read(out))['counts']), (1, {'same': 8, 'changed': 1}))
        self.assertTrue(said.startswith('Different. Of 9 tensors: 1 changed.'))
        self.assertEqual(self.cli('--top', '3', a, a)[0], 0)


if __name__ == '__main__':
    unittest.main(verbosity=1)
