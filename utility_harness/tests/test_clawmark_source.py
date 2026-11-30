"""Opt-in contract checks against an untouched pinned public checkout."""
import ast
import logging
import os
from pathlib import Path
import unittest
from types import SimpleNamespace as NS

from utility_harness.adapters.clawmark import ClawMarkAdapter, native_loader, run_checkers, parse_notification


@unittest.skipUnless(os.environ.get('CLAWMARK_SOURCE'), 'Set CLAWMARK_SOURCE to pinned public checkout')
class PinnedSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_corpus_and_native_checker_parity(self):
        root = Path(os.environ['CLAWMARK_SOURCE']).resolve()
        a = ClawMarkAdapter({'checkout': str(root)})
        self.assertEqual(len(a.cases()), 100)
        self.assertEqual(sum(c['stages'] for c in a.cases()), 290)
        # Extract the exact upstream methods without importing its optional live
        # service dependencies or invoking OpenClaw. No copied scoring fixture.
        tree = ast.parse((root / 'src/clawmark/orchestrator.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Orchestrator')
        methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and n.name in {'_run_checkers', '_parse_notification'}]
        import importlib
        native_loader(root)
        models = importlib.import_module('clawmark.models')
        scope = dict(Any=object, RubricEntry=models.RubricEntry, TaskContext=object,
                     EvaluationResult=models.EvaluationResult,
                     RubricItemResult=models.RubricItemResult, logger=logging.getLogger(__name__))
        module = ast.Module(body=methods, type_ignores=[])
        exec(compile(module, str(root / 'src/clawmark/orchestrator.py'), 'exec'), scope)
        async def yes(ctx): return True
        async def no(ctx): return False
        async def broken(ctx): raise ValueError('expected')
        entries = [models.RubricEntry(str(i), fn, weight) for i, (fn, weight) in
                   enumerate([(yes, 2), (no, 1), (broken, 3)])]
        native = await scope['_run_checkers'](None, entries, NS())
        items, score = await run_checkers(entries, NS())
        self.assertEqual(score, native.score)
        self.assertEqual([(r['passed'], r['weight']) for r in items],
                         [(r.passed, r.weight) for r in native.results])
        for value in ['hello', None, {'notification': 'update', 'time': '08:00'}]:
            self.assertEqual(parse_notification(value), scope['_parse_notification'](value))
