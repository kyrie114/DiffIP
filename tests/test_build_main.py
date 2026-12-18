"""build_main must return a 5-tuple on every branch (regression test).

collect.py / adv_weight_cos.py / collect_reef_tqa.py unpack five values,
while collect_reef.py unpacks four. The plain branch historically returned
four, crashing `collect.py main victim`; the other branches returned five,
crashing `collect_reef.py` on weight_perm/prune_dpoff. The contract is the
docstring's (model, tok, embed_fn, perm_idx, kept_layers) — every branch
returns exactly five items.
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "tools"))
sys.path.insert(0, os.path.join(_ROOT, "experiments/v4"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import common  # noqa: E402


def _fake_load(_mid):
    emb = torch.nn.Embedding(16, 8)
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8, num_hidden_layers=4),
        get_input_embeddings=lambda: emb,
    )
    return model, object()


class BuildMainArityTest(unittest.TestCase):
    def _build(self, name):
        with mock.patch.object(common, "load", _fake_load), \
                mock.patch.object(common, "model_path", lambda n: n), \
                mock.patch.object(common, "make_permutation",
                                  lambda dim, seed=0: torch.eye(dim)), \
                mock.patch.object(common, "apply_linear_residual_transform",
                                  lambda *a, **k: None), \
                mock.patch.object(common, "prune_layers",
                                  lambda m, drop: [0, 1, 2]):
            return common.build_main(name)

    def test_every_branch_returns_five_values(self):
        # one name per branch: plain / weight_perm / prune_dpoff / drop*_chat
        for name in ("victim", "neg_qwen2_5_7b", "weight_perm",
                     "prune_dpoff", "drop8_chat"):
            with self.subTest(name=name):
                result = self._build(name)
                self.assertEqual(len(result), 5, f"{name} returned {result!r}")

    def test_collect_py_unpack_pattern(self):
        # the exact unpack used by collect.py:67 must not raise
        for name in ("victim", "weight_perm", "prune_dpoff"):
            with self.subTest(name=name):
                m, tok, emb, perm_idx, _kept = self._build(name)
                self.assertTrue(callable(emb))
