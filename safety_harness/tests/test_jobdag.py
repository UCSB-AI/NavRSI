import unittest
from safety_harness.jobdag import ready_jobs, REQUIRED
class DagTests(unittest.TestCase):
    def test_capacity_dependencies_seed_order_and_gates(self):
        def job(name,seed=42,**kwargs):
            return dict(id=name,seed=seed,status='pending',resources={'api':1},**kwargs)
        jobs=[job('a'),job('b',43),job('c',depends=['a'])]
        self.assertEqual([j['id'] for j in ready_jobs(jobs,{'api':2})],['a'])
        jobs[0]['status']='complete'
        self.assertEqual([j['id'] for j in ready_jobs(jobs,{'api':2})],['c'])
        jobs[2]['status']='complete'
        self.assertEqual([j['id'] for j in ready_jobs(jobs,{'api':2})],['b'])
        jobs=[job('formal',formal=True,gates={})]
        self.assertEqual(ready_jobs(jobs,{'api':1}),[])
        jobs[0]['gates']={g:True for g in REQUIRED}
        self.assertEqual(len(ready_jobs(jobs,{'api':1})),1)
    def test_cycle(self):
        jobs=[dict(id='a',status='pending',depends=['a'])]
        with self.assertRaises(ValueError): ready_jobs(jobs,{})

    def test_submission_uncertainty_reserves_capacity_and_refreshes_owned_ids(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from safety_harness.storage import write,read
        from safety_harness.jobdag import submit_ready, refresh
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);script=root/'job.sh';script.write_text('#!/bin/sh\nexit 0\n')
            state=root/'state.json';registry=root/'registry.json'
            job=dict(id='owned',status='pending',resources={'cpu':1},script=str(script))
            write(state,dict(capacity={'cpu':1},jobs=[job]))
            def uncertain(*args,**kwargs):raise RuntimeError('connection lost after submission')
            with self.assertRaises(RuntimeError):submit_ready(state,registry,runner=uncertain)
            self.assertEqual(read(state)['jobs'][0]['status'],'submitting')
            jobs=read(state)['jobs']+[dict(id='other',status='pending',resources={'cpu':1})]
            self.assertEqual(ready_jobs(jobs,{'cpu':1}),[])
            # Recover the exact ID after external reconciliation; never submit again.
            value=read(state);value['jobs'][0]['slurm_id']='123';write(state,value)
            def observed(command,**kwargs):
                self.assertIn('123',command)
                return SimpleNamespace(stdout='123|COMPLETED|0:0|\n123.batch|COMPLETED|0:0|\n')
            self.assertEqual(refresh(state,runner=observed)['jobs'][0]['status'],'complete')

    def test_submission_preserves_registry_changes_during_sbatch(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from safety_harness.storage import write, read
        from safety_harness.jobdag import submit_ready
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); script=root/'job.sh'; script.write_text('#!/bin/sh\nexit 0\n')
            state=root/'state.json'; registry=root/'registry.json'
            write(state,dict(capacity={'cpu':1},jobs=[dict(id='own',status='pending',resources={'cpu':1},script=str(script))]))
            def submitted(*args, **kwargs):
                write(registry, {'another_controller': {'slurm_id':'777'}})
                return SimpleNamespace(stdout='778\n')
            submit_ready(state,registry,runner=submitted)
            self.assertEqual(set(read(registry)), {'another_controller','own'})
