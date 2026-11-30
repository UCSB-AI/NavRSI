"""GEPA reflection through the existing isolated, file-artifact Claude transport."""
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from safety_harness.budget import admit_stage, record_event
from safety_harness.evosafe.roles import RoleRunner
from safety_harness.storage import read, write, redact_record


class ClaudeReflection:
    def __init__(self, config, run, budget):
        self.config, self.run, self.budget = config, Path(run), budget
        self.settings = dict(config['search']['proposer'])
        if (self.settings.get('backend'), self.settings.get('model')) != ('claude_cli', 'claude-opus-5-5'):
            raise ValueError('GEPA reflection requires Claude CLI claude-opus-5-5')

    def __call__(self, prompt):
        if not isinstance(prompt, str):
            raise ValueError('Only text reflection is supported')
        if not admit_stage(self.run, self.budget):
            raise RuntimeError('Canonical optimization budget exhausted before reflection')
        identity = 'gepa-reflection-' + uuid4().hex
        root = self.run / 'private/optional/gepa' / identity
        root.mkdir(parents=True)
        package = Path(__file__).parents[1]
        contract = (package / 'core/contracts.py').read_text() + '\n' + (package / 'docs/HOOKS.md').read_text()
        request = redact_record(dict(role='reflection', contract=contract,
            prompt='Follow the supplied GEPA reflective mutation request. Preserve its algorithm. '
                   'Return JSON {"text": "your response to the request, including the proposed '
                   'complete Python source in a fenced block"} in output/response.json. '
                   'Optimize only the five hooks; use only supplied search evidence.\n' + prompt), self.config)
        service = SimpleNamespace(config=self.config, run=self.run,
                                  redaction_config=lambda: self.config)
        write(root / 'request.json', request)
        usage = {}
        try:
            response, usage, missing = RoleRunner(service).claude(request, self.settings, root, 1)
            if missing:
                usage = {}
                raise RuntimeError('Claude CLI returned missing usage')
            if not isinstance(response.get('text'), str):
                raise ValueError('GEPA reflection artifact requires text')
            return response['text']
        except Exception as error:
            write(root / 'failure.json', redact_record(dict(error_type=type(error).__name__,
                error=str(error),timeout_seconds=self.settings.get('timeout_seconds')), self.config))
            raise
        finally:
            # Include failed calls and preserve raw envelope; never infer zero cost.
            envelope = root / 'cli_001.json'
            raw = read(envelope) if envelope.exists() else usage
            record_event(self.run, phase='proposal', role='reflection', usage=raw,
                         event_id=identity)


class BoundedDiagnosticReflection:
    """Limit real CLI invocations; upstream fallback must not repeat a timeout.

    Pass ``should_stop`` to GEPA's native stop_callbacks. Cached target evaluation
    and native mutation/acceptance are untouched. This is a diagnostic limit,
    independent of the formal token budget.
    """
    def __init__(self, reflection, max_calls=1):
        if type(max_calls) is not int or max_calls<1:
            raise ValueError('Diagnostic reflection limit must be positive')
        self.reflection=reflection
        self.max_calls=max_calls
        self.calls=0
        self.failures=[]

    def __call__(self,prompt):
        if self.calls>=self.max_calls:
            raise RuntimeError('Diagnostic reflection call limit reached; no additional CLI invoked')
        self.calls+=1
        try:
            return self.reflection(prompt)
        except Exception as error:
            self.failures.append(dict(error_type=type(error).__name__,error=str(error)))
            raise

    def should_stop(self,*_):
        return self.calls>=self.max_calls


def recover_interrupted_reflections(run,proof):
    """Journal unknown spend for terminal-job interruptions, once per request."""
    from hashlib import sha256
    from shutil import copy2
    from safety_harness.storage import digest
    run=Path(run)
    if proof.get('state') not in {'TIMEOUT','CANCELLED','FAILED','NODE_FAIL','OUT_OF_MEMORY'} or not proof.get('job_id'):
        raise ValueError('A terminal Slurm job proof is required')
    snapshot=run/'private/acceptance_recovery'/('job-'+str(proof['job_id']))
    snapshot.mkdir(parents=True,exist_ok=True)
    for filename in ('run.json','acceptance_inputs.json','estimated_usage_accounting.json','acceptance.json'):
        source=run/'private'/filename
        if source.exists() and not (snapshot/filename).exists():copy2(source,snapshot/filename)
    recovered=[]
    for root in sorted((run/'private/optional/gepa').glob('gepa-reflection-*')):
        request=root/'request.json';identity=root.name
        event=run/'private/optimization_events'/(digest(identity)+'.json')
        if not request.exists() or event.exists():continue
        backup=run/'private/acceptance_recovery'/('job-'+str(proof['job_id']))/identity
        backup.mkdir(parents=True,exist_ok=True)
        for path in root.iterdir():
            if path.is_file() and not (backup/path.name).exists():copy2(path,backup/path.name)
        evidence=dict(job=proof,request_sha256=sha256(request.read_bytes()).hexdigest(),
            reason='CLI interrupted before final usage envelope; preserve unknown usage, estimate separately')
        write(backup/'interruption.json',evidence)
        record_event(run,phase='proposal',role='reflection',usage=dict(usage_missing=True,
            interrupted_job=str(proof['job_id'])),event_id=identity)
        recovered.append(identity)
    return recovered
