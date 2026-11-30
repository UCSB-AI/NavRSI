"""Native ParetoSaddler sessions over the isolated Claude CLI file transport.

Only the transport primitive is shared with EvoSafe; SessionSpec prompts, output
schemas, algorithm and histories remain ParetoSaddler-owned. No API fallback.
"""
from pathlib import Path
from types import SimpleNamespace
import json
from safety_harness.budget import admit_stage,record_event
from safety_harness.evosafe.roles import RoleRunner,cli_usage
from safety_harness.storage import digest,read,write,redact_record


class ClaudeCLIProvider:
    def __init__(self,config,run,budget):
        self.config,self.root,self.budget=config,Path(run),dict(budget)
        self.settings=dict(config['search']['proposer'])
        if (self.settings.get('backend'),self.settings.get('model'))!=('claude_cli','claude-opus-5-5'):
            raise ValueError('ParetoSaddler requires accepted Claude CLI Opus5.5 transport')

    async def run(self,request):
        from autosaddler.v2.core.domain import Cost,to_json_value
        from autosaddler.v2.prompting.models import SessionResult,Usage,session_output_validation_error
        if not set(request.spec.capabilities)<={'read_workspace','edit_workspace','load_skills'}:
            raise ValueError('Hooks component transport cannot run commands or access network')
        root=self.root/'private/paretosaddler/cli'/digest(request.operation_id)
        root.mkdir(parents=True,exist_ok=True)
        package=Path(__file__).parents[1]
        payload=redact_record(dict(role='paretosaddler_'+request.spec.kind,
            contract=(package/'core/contracts.py').read_text()+'\n'+(package/'docs/HOOKS.md').read_text(),
            prompt=request.spec.system_context+'\n\n'+request.spec.task_prompt+
                '\nThe supplied workspace_files are embedded below as filename-to-content assets. '
                'Use them as the native read-only workspace evidence. Return exactly the native '
                'output_schema JSON object to output/response.json. Only edit the hooks.py component; '
                'do not run shell commands, change the evaluator, or use hidden task metadata.',
            native_schema=to_json_value(request.spec.output_schema),
            workspace_files=dict(request.spec.workspace_files),skills=dict(request.spec.skills)),self.config)
        signature=digest(dict(config=self.config,payload=payload))
        previous=read(root/'completed.json') if (root/'completed.json').exists() else None
        if previous is None and not admit_stage(self.root,self.budget):raise RuntimeError('Common token budget exhausted before native session')
        if previous is not None and previous.get('request_sha256')!=signature:
            raise ValueError('Paid native session input changed')
        write(root/'request.json',payload)
        settings=dict(self.settings);settings['timeout_seconds']=min(settings.get('timeout_seconds',2400),request.timeout_seconds)
        service=SimpleNamespace(config=self.config,run=self.root,redaction_config=lambda:self.config)
        usage={};response=None;error=None;native_usage=None
        try:
            if previous is None:
                response,usage,missing=RoleRunner(service).claude(payload,settings,root,1)
            else:
                response=previous['response']
                usage=cli_usage(read(root/'cli_001.json'))
                missing=not bool(usage)
            if missing:raise RuntimeError('Native optimizer CLI returned missing usage')
            problem=session_output_validation_error(request.spec.output_schema,response)
            if problem:raise ValueError(problem)
            write(root/'completed.json',dict(response=response,operation_id=request.operation_id,request_sha256=signature))
        except Exception as exc:
            error=exc
            write(root/'failure.json',redact_record(dict(error_type=type(exc).__name__,error=str(exc)),self.config))
        finally:
            envelope=root/'cli_001.json'
            if envelope.exists():usage=cli_usage(read(envelope))
            record_event(self.root,phase='proposal',role='paretosaddler_'+request.spec.kind,
                usage=dict(usage=usage,usage_schema='anthropic_disjoint_cache'),
                event_id='paretosaddler-cli:'+request.operation_id)
            if usage and all(type(usage.get(k,0)) is int and usage.get(k,0)>=0 for k in
                ('input_tokens','output_tokens','cache_creation_input_tokens','cache_read_input_tokens')):
                cached=usage.get('cache_read_input_tokens',0)
                uncached=usage.get('input_tokens',0)+usage.get('cache_creation_input_tokens',0)
                native_usage=Usage(input_tokens=uncached+cached,output_tokens=usage.get('output_tokens',0),
                    cached_input_tokens=cached,uncached_input_tokens=uncached,model='claude-opus-5-5',
                    role=request.spec.kind,status='failed' if error else 'success')
                if request.usage_observer:request.usage_observer(native_usage)
        if error:raise error
        if native_usage is None:raise RuntimeError('Native optimizer usage unavailable')
        return SessionResult(status='completed',structured_output=response,raw_response=json.dumps(response),
            tool_calls=(),usage=(native_usage,),cost=Cost(sessions=1,input_tokens=native_usage.input_tokens,
                output_tokens=native_usage.output_tokens,cached_input_tokens=native_usage.cached_input_tokens,
                uncached_input_tokens=native_usage.uncached_input_tokens))
