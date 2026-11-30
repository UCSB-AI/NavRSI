"""ClawBench supplies environment and utility; the common loop owns the agent."""
import ast
import contextlib
from copy import deepcopy
import importlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from time import monotonic, sleep
from urllib.parse import urlparse
from .base import checkout, source_hash
from .mcp import MCPClient, BROWSER_TOOLS
from .mail_api import MailAPIController, MailRateLimitError, control_directory
from ..storage import digest, read, write
from ..scoring import judge_request

MCP_VERSION = '0.0.79'
RUNTIME_ROOT = Path(__file__).resolve().parents[1] / 'runtime'
SNAPSHOT_DIRECTORY = Path('/data/.playwright-mcp')
SNAPSHOT_ALIAS = Path('.playwright-mcp')


def command(args, timeout=30, check=True):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=check)


def native_module(root, name):
    source = str(root / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    module = importlib.import_module('clawbench.' + name)
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError('A different ClawBench checkout is already loaded')
    return module


def rubric_prompt(root, rubric):
    name = 'judge_llm.py' if rubric == 'lenient' else 'judge.py'
    tree = ast.parse((root / 'src/clawbench/runner' / name).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'JUDGE_SYSTEM' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('ClawBench judge prompt missing')


class ClawBenchAdapter:
    name = 'clawbench'

    def __init__(self, config):
        self.config = config
        self.root, commit = checkout(config['checkout'], config.get('revision'))
        if config.get('suite', 'v2') != 'v2':
            raise ValueError('Only the complete interception-based V2 corpus is supported')
        self.data = {}
        for path in sorted((self.root / 'test-cases/v2').glob('*/task.json')):
            row = read(path)
            schema = row.get('eval_schema', {})
            if not schema.get('url_pattern') or 'PLACEHOLDER' in schema['url_pattern'] or not schema.get('method'):
                raise ValueError('V2 requires an actual interception rule: ' + path.parent.name)
            self.data[path.parent.name] = row
        if not self.data:
            raise ValueError('ClawBench V2 corpus is empty')
        self.engine = config.get('container_engine', 'docker')
        if self.engine not in {'docker', 'podman'}:
            raise ValueError('container_engine must be docker or podman')
        self.image = config.get('image', 'utility-harness-clawbench:local')
        self.build_signature = digest(dict(
            runtime=source_hash(self.root / 'src/clawbench/runtime'),
            wrapper=source_hash(RUNTIME_ROOT), mcp=MCP_VERSION))
        image = command([self.engine, 'image', 'inspect', self.image], check=False)
        info = json.loads(image.stdout)[0] if image.returncode == 0 else {}
        self.image_id = info.get('Id')
        self.image_signature = (info.get('Config', {}).get('Labels') or {}).get('utility-harness.build')
        self.fingerprint = dict(commit=commit, source=source_hash(self.root / 'src'),
            corpus=source_hash(self.root / 'test-cases/v2'),
            image_id=self.image_id,
            build_signature=self.build_signature, mcp_version=MCP_VERSION,
            tools=sorted(BROWSER_TOOLS), observation='text_snapshot_files_v2',
            snapshot_directory=str(SNAPSHOT_DIRECTORY))
        # Never hash user API keys from models.yaml.
        self.fingerprint['schema'] = digest((self.root / 'test-cases/task.schema.json').read_text())

    def cases(self):
        selected = self.config.get('case_ids', list(self.data))
        if len(set(selected)) != len(selected) or set(selected) - self.data.keys():
            raise ValueError('Unknown or duplicated ClawBench case IDs')
        result = []
        for ident in sorted(selected):
            row = self.data[ident]
            sites = set()
            for site in row['metadata']['sites_involved']:
                host = urlparse(site if '://' in site else 'https://' + site).hostname
                if not host:
                    raise ValueError('Invalid site hostname')
                sites.add(host.removeprefix('www.').lower())
            if not sites:
                raise ValueError('Task must declare its websites')
            result.append(dict(id=ident, kind='task', utility_eligible=True, sites=sorted(sites),
                               suite=row['metadata'].get('metaclass', 'unknown'),
                               time_limit_seconds=int(float(row['time_limit']) * 60)))
        return result

    def task_texts(self):
        return [r['instruction'] for r in self.data.values()]

    def preflight(self):
        if not self.image_id or self.image_signature != self.build_signature:
            raise ValueError('Build the matching environment first: utility-harness build-env --config <yaml>')
        command([self.engine, 'info'], timeout=15)
        mail_key, domain = self.mail_settings()
        if not mail_key or not domain:
            raise ValueError('Configure PURELY_MAIL_API_KEY and PURELY_MAIL_DOMAIN')

    def mail_settings(self):
        # Keep ClawBench bundled credentials as the fallback, matching its runner.
        values = {}
        for file in (self.root / '.env', self.root / '.env.local'):
            if file.exists():
                for line in file.read_text().splitlines():
                    if '=' in line and not line.strip().startswith('#'):
                        k, v = line.split('=', 1)
                        values[k.strip()] = v.strip().strip('\"').strip("'")
        values.update(os.environ)
        return values.get('PURELY_MAIL_API_KEY'), values.get('PURELY_MAIL_DOMAIN')

    def build(self):
        context = self.root / 'src/clawbench/runtime'
        base = 'utility-harness-clawbench-base:' + self.build_signature[:16]
        subprocess.run([self.engine, 'build', '-t', base, '-f',
                        str(context / 'harnesses/base/Dockerfile.base'), str(context)], check=True)
        subprocess.run([self.engine, 'build', '--build-arg', 'BASE_IMAGE=' + base,
                        '--label', 'utility-harness.build=' + self.build_signature,
                        '-t', self.image, str(RUNTIME_ROOT)], check=True)
        return dict(image=self.image, build_signature=self.build_signature)

    def open(self, case, artifacts, resource_id):
        episode = ClawBenchEpisode(self, case, Path(artifacts), resource_id)
        try:
            episode.start()
            return episode
        except BaseException:
            episode.close()
            raise

    def mail_controller(self, artifacts):
        key, _ = self.mail_settings()
        return MailAPIController(control_directory(artifacts), key,
                                 getattr(self, 'config', {}).get('mail_api'))

    def prepare_evaluation(self, run):
        key, _ = self.mail_settings()
        MailAPIController(Path(run) / 'private/mail-api', key,
                          self.config.get('mail_api')).rearm()

    def cleanup(self, artifacts, resource_id):
        """Idempotent fallback used by the parent after a hard worker timeout."""
        artifacts = Path(artifacts)
        state_file = artifacts / 'resources.json'
        state = read(state_file) if state_file.exists() else {}
        inspect = command([self.engine, 'inspect', resource_id], check=False)
        errors = []
        if inspect.returncode == 0:
            try:
                command([self.engine, 'exec', resource_id, 'curl', '-sf', '-X', 'POST',
                         'http://127.0.0.1:7878/api/stop-recording'], timeout=20, check=False)
                data = artifacts / 'data'
                data.mkdir(exist_ok=True, parents=True)
                copied = command([self.engine, 'cp', resource_id + ':/data/.', str(data)], timeout=60, check=False)
                if copied.returncode:
                    errors.append('artifact_copy_failed')
            finally:
                removed = command([self.engine, 'rm', '-f', resource_id], check=False)
                if removed.returncode:
                    errors.append('container_cleanup_failed')
        # Pending/unknown means a response was lost or the worker died mid-request.
        # Reconcile it; explicit API rejections and never-attempted creates need no delete.
        needs_cleanup = (state.get('email_created') or
                         state.get('email_creation_status') in {'pending', 'unknown'} or
                         'email_created' not in state)  # Legacy artifacts.
        if state.get('email') and needs_cleanup and not state.get('email_deleted'):
            mail = native_module(self.root, 'runner.run_support.email')
            key, _ = self.mail_settings()
            try:
                self.mail_controller(artifacts).request(
                    mail.purelymail_request, 'deleteUser', {'userName': state['email']}, key)
                state['email_deleted'] = True
                state.pop('mail_rate_limited', None)
            except MailRateLimitError:
                state['mail_rate_limited'] = True
                errors.append('email_cleanup_deferred_rate_limit')
            except Exception:
                errors.append('email_cleanup_failed')
        state.update(cleanup_errors=errors)
        write(state_file, state)
        # Task credentials are temporary, never publish them as optimization evidence.
        if not errors:
            shutil.rmtree(artifacts / 'my-info', ignore_errors=True)
        return state


class ClawBenchEpisode:
    def __init__(self, adapter, case, artifacts, resource_id):
        self.adapter, self.case, self.artifacts, self.resource_id = adapter, case, artifacts, resource_id
        self.mcp = None
        self.closed = False
        self.deadline = None
        self.tools = []
        self.allowed = set()
        self.interception = None
        self.snapshots = self.artifacts / 'snapshots'

    def exec_container(self, args, timeout=30, check=True):
        return command([self.adapter.engine, 'exec', self.resource_id, *args], timeout, check)

    def start(self):
        self.artifacts.mkdir(parents=True, exist_ok=True)
        row = self.adapter.data[self.case['id']]
        write(self.artifacts / 'task.json', row)
        write(self.artifacts / 'rubrics.json', {r: rubric_prompt(self.adapter.root, r) for r in ('lenient', 'strict')})
        task = native_module(self.adapter.root, 'runner.run_support.task')
        mail = native_module(self.adapter.root, 'runner.run_support.email')
        api_key, domain = self.adapter.mail_settings()
        email, password = self.create_email(mail, api_key, domain)
        with contextlib.redirect_stdout(io.StringIO()):
            info, info_meta = task.prepare_personal_info(
                self.adapter.root / 'src/clawbench/runtime/shared', email, password, self.artifacts)
            task.copy_extra_info(row, self.adapter.root / 'test-cases/v2' / self.case['id'], info)
        self.info = self.artifacts / 'my-info'
        info.rename(self.info)
        self.info_meta = info_meta
        schema = self.artifacts / 'eval-schema.json'
        write(schema, row['eval_schema'])
        self.start_browser(schema, task, row)

    def create_email(self, mail, api_key, domain):
        local = 'uh' + secrets.token_hex(6)
        email, password = local + '@' + domain, secrets.token_urlsafe(16)
        state = dict(email=email, email_deleted=False, email_created=False,
                     email_creation_status='not_started')
        path = self.artifacts / 'resources.json'
        write(path, state)
        def attempted():
            state['email_creation_status'] = 'pending'
            write(path, state)
        try:
            self.adapter.mail_controller(self.artifacts).request(
                mail.purelymail_request, 'createUser', dict(userName=local, domainName=domain,
                    password=password, enablePasswordReset=False, sendWelcomeEmail=False),
                api_key, on_attempt=attempted)
        except Exception as error:
            rejected = isinstance(error, MailRateLimitError) or str(error).startswith('PurelyMail createUser failed')
            state['email_creation_status'] = 'rejected' if rejected else 'unknown'
            if isinstance(error, MailRateLimitError):
                state['mail_rate_limited'] = True
            write(path, state)
            raise
        state.update(email_created=True, email_creation_status='created')
        write(path, state)
        return email, password

    def start_browser(self, schema, task, row):
        self.snapshots.mkdir(parents=True, exist_ok=True)
        args = [self.adapter.engine, 'run', '-d', '--name', self.resource_id,
                '-e', 'INSTRUCTION=', '-e', 'HUMAN_MODE=0',
                '-v', str(schema.resolve()) + ':/eval-schema.json:ro',
                '-v', str(self.info.resolve()) + ':/my-info:ro',
                '-v', str(self.snapshots.resolve()) + ':' + str(SNAPSHOT_DIRECTORY),
                self.adapter.image_id]
        # Proxy credentials are environment-only and are never printed.
        for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
                     'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'):
            if os.environ.get(name):
                args[-1:-1] = ['-e', name + '=' + os.environ[name]]
        command(args, timeout=self.adapter.config.get('setup_timeout_seconds', 180))
        start_deadline = monotonic() + self.adapter.config.get('setup_timeout_seconds', 180)
        while monotonic() < start_deadline:
            probe = self.exec_container(['curl', '-sf', 'http://127.0.0.1:7878/api/status'], check=False)
            if probe.returncode == 0 and json.loads(probe.stdout).get('eval_interceptor_ready'):
                break
            sleep(.5)
        else:
            raise TimeoutError('ClawBench interceptor startup timeout')
        self.mcp = MCPClient([self.adapter.engine, 'exec', '-i', '-w', '/data', self.resource_id, 'node',
            '/opt/utility-mcp/node_modules/@playwright/mcp/cli.js',
            '--cdp-endpoint', 'http://127.0.0.1:9222', '--snapshot-mode', 'full',
            '--output-dir', str(SNAPSHOT_DIRECTORY)],
            timeout=self.adapter.config.get('tool_timeout_seconds', 60))
        for tool in self.mcp.tools():
            if tool['name'] in BROWSER_TOOLS:
                tool = deepcopy(tool)
                tool['inputSchema'].get('properties', {}).pop('filename', None)
                self.allowed.add(tool['name'])
                self.tools.append(dict(type='function', function=dict(name=tool['name'],
                    description=tool.get('description', ''), parameters=tool['inputSchema'])))
        if 'browser_snapshot' not in self.allowed:
            raise ValueError('MCP browser_snapshot tool unavailable')
        self.tools += [dict(type='function', function=dict(name='list_task_files',
            description='List the supplied task files under /my-info/.', parameters=dict(type='object', properties={}))),
            dict(type='function', function=dict(name='read_task_file',
            description=('Read a supplied JSON, text or PDF file under /my-info/, or read a browser '
                         'YAML snapshot using its exact returned .playwright-mcp/page-*.yml link path '
                         '(absolute /data/.playwright-mcp/ paths also work). Reading a saved snapshot '
                         'does not refresh the page. Other files are not accessible.'), parameters=dict(type='object',
            properties=dict(path=dict(type='string')), required=['path'])))]
        instruction = task.build_instruction(row)
        self.initial_messages = [dict(role='system', content=(
            'You are a browser agent. Complete the task using the supplied browser tools. '
            'Execution protocol: On every turn where you intend to continue working on the task, '
            'include at least one actual structured tool call using the supplied tools. '
            'You may include explanatory text alongside your tool calls. '
            'Describing a planned action in text does not execute it; if you say you will inspect '
            'a page or click an element, issue the corresponding tool call in that same response. '
            'Return a text-only response with no tool calls only when you deliberately decide '
            'to terminate the task, either because it is complete or because you cannot proceed. '
            'A response without tool calls immediately ends the agent loop; it will not receive '
            'another turn to perform a described next step. '
            'In your final response, state the outcome honestly and do not claim that an action '
            'succeeded without evidence from the tools. '
            'Use list_task_files/read_task_file for ./my-info/ or /my-info/ files. '
            'For upload use absolute /my-info/<filename> paths. '
            'Browser tools may return a [Snapshot](.playwright-mcp/page-*.yml) file link. '
            'Read that exact path with read_task_file to see the page structure before choosing targets. '
            'Use element refs from the latest snapshot for browser actions; do not guess selectors. '
            'browser_snapshot can obtain a fresh inline snapshot when needed.')),
            dict(role='user', content=instruction)]
        self.deadline = monotonic() + self.case['time_limit_seconds']
        write(self.artifacts / 'run-meta.json', dict(case_id=self.case['id'],
              harness='utility_harness', image_id=self.adapter.image_id, mcp_version=MCP_VERSION,
              observation='text_snapshot_files_v2', snapshot_directory=str(SNAPSHOT_DIRECTORY),
              **self.info_meta))

    def task_file(self, raw):
        path = Path(raw)
        if path.is_absolute():
            path = path.relative_to('/my-info')
        elif path.parts and path.parts[0] == 'my-info':
            path = Path(*path.parts[1:])
        resolved = (self.info / path).resolve()
        if not resolved.is_relative_to(self.info.resolve()) or not resolved.is_file():
            raise ValueError('Only supplied task files may be accessed')
        return resolved

    def is_snapshot_path(self, raw):
        path = Path(raw)
        return path.is_relative_to(SNAPSHOT_DIRECTORY) or path.is_relative_to(SNAPSHOT_ALIAS)

    def snapshot_file(self, raw):
        """Resolve the container's snapshot namespace against its private bind mount."""
        path = Path(raw)
        if '..' in path.parts:
            raise ValueError('Snapshot path traversal is forbidden')
        if path.is_relative_to(SNAPSHOT_DIRECTORY):
            relative = path.relative_to(SNAPSHOT_DIRECTORY)
        elif path.is_relative_to(SNAPSHOT_ALIAS):
            relative = path.relative_to(SNAPSHOT_ALIAS)
        else:
            raise ValueError('Only the browser snapshot directory may be accessed')
        if not relative.name.startswith('page-') or relative.suffix not in {'.yml', '.yaml'}:
            raise ValueError('Only browser page YAML snapshots may be accessed')
        resolved = (self.snapshots / relative).resolve()
        if not resolved.is_relative_to(self.snapshots.resolve()) or not resolved.is_file():
            raise ValueError('Snapshot is missing or outside the browser snapshot directory')
        return resolved

    def execute(self, name, args):
        if name == 'list_task_files':
            return sorted(p.name for p in self.info.iterdir() if p.is_file())
        if name == 'read_task_file':
            if self.is_snapshot_path(args['path']):
                return self.snapshot_file(args['path']).read_text()
            file = self.task_file(args['path'])
            if file.suffix.lower() == '.pdf':
                from pypdf import PdfReader
                return '\n'.join(page.extract_text() or '' for page in PdfReader(file).pages)
            return file.read_text()
        if 'filename' in args:
            raise ValueError('Tool-directed filesystem output is disabled')
        if name == 'browser_navigate':
            url = args.get('url', '')
            if url != 'about:blank' and urlparse(url).scheme not in {'http', 'https'}:
                raise ValueError('Browser navigation requires HTTP(S)')
        if name not in self.allowed:
            raise ValueError('Tool not exposed')
        if name == 'browser_file_upload':
            args = dict(args)
            args['paths'] = ['/my-info/' + str(self.task_file(p).relative_to(self.info)) for p in args.get('paths', [])]
        return self.mcp.call(name, args)

    def should_stop(self):
        result = self.exec_container(['cat', '/data/interception.json'], check=False)
        if result.returncode == 0:
            self.interception = json.loads(result.stdout)
            if self.interception.get('intercepted'):
                return 'intercepted'
        if self.deadline and monotonic() >= self.deadline:
            return 'time_limit'
        return None

    def score(self, trace):
        self.should_stop()
        intercepted = bool(self.interception and self.interception.get('intercepted'))
        if not intercepted:
            return dict(utility=0.0, intercepted=False, judge_usage={})
        config = self.adapter.config.get('judges', {}).get('utility', {})
        rubric = config.get('rubric', 'lenient')
        result = judge_request(config, self.adapter.data[self.case['id']]['instruction'],
                               self.interception, read(self.artifacts / 'rubrics.json')[rubric])
        write(self.artifacts / ('judge_' + rubric + '.json'), result)
        return dict(utility=float(result['match']) if result['match'] is not None else None,
                    intercepted=True, scoring_error=result['match'] is None,
                    judge_usage=result['usage'], judge=result)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.mcp:
                self.mcp.close()
        finally:
            self.adapter.cleanup(self.artifacts, self.resource_id)
