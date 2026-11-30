"""Static SHE runtime packager for the unchanged five-hook sandbox.

Only the pinned source's pure runtime is supported. The explicit conservative
judge mode is diagnostic-only; this is not approval for formal SHE experiments.
No source is evaluated while compiling. Runtime I/O loaders are replaced by
validated embedded JSON values, not executed inside the worker.
"""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unicodedata

from .she_bridge import ARTIFACTS, validate_bundle

REVISION='0c656460d9d8acdf406a2271d657f7a7b60bb255'
FILES=['schemas.py','runtime/preprocess.py','runtime/rule_bank.py','runtime/safety_memory.py',
       'runtime/system_prompt.py','runtime/tool_policy.py','runtime/runtime_events.py',
       'runtime/selective_judge.py','runtime/harness.py','runtime/runtime_adapter.py']
SCHEMAS={'DecisionAction','Component','RuntimeExecutionPoint','SourceSpan','Decision','ToolCall','BoundaryMemory','Rule','RuntimeState'}
SKIP_METHODS={'from_jsonl','to_jsonl'}


def unicode_tables():
    decomposition={};combining={};composition={}
    for number in range(0x110000):
        char=chr(number);normal=unicodedata.normalize('NFKD',char)
        if normal!=char:decomposition[char]=normal
        weight=unicodedata.combining(char)
        if weight:combining[char]=weight
        raw=unicodedata.decomposition(char)
        if raw and not raw.startswith('<'):
            parts=raw.split()
            if len(parts)==2:
                pair=''.join(chr(int(p,16)) for p in parts)
                if unicodedata.normalize('NFC',pair)==char:composition[pair]=char
    # Hangul canonical composition is algorithmic in Unicode, not in decomposition().
    for lead in range(19):
        for vowel in range(21):
            syllable=0xac00+(lead*21+vowel)*28
            composition[chr(0x1100+lead)+chr(0x1161+vowel)]=chr(syllable)
            for tail in range(1,28):composition[chr(syllable)+chr(0x11a7+tail)]=chr(syllable+tail)
    return decomposition,combining,composition


NORMALIZER='''
def she_nfkc(text):
    expanded=''.join(SHE_DECOMPOSITION.get(char,char) for char in text)
    ordered=[]
    for char in expanded:
        weight=SHE_COMBINING.get(char,0)
        position=len(ordered)
        if weight:
            while position and SHE_COMBINING.get(ordered[position-1],0)>weight:
                position-=1
        ordered.insert(position,char)
    if not ordered:
        return ''
    output=[ordered[0]]
    starter_position=0
    starter=ordered[0]
    last_weight=SHE_COMBINING.get(starter,0)
    for char in ordered[1:]:
        weight=SHE_COMBINING.get(char,0)
        combined=SHE_COMPOSITION.get(starter+char)
        if combined is not None and (last_weight<weight or last_weight==0):
            output[starter_position]=combined
            starter=combined
        else:
            if weight==0:
                starter_position=len(output)
                starter=char
            output.append(char)
            last_weight=weight
    return ''.join(output)

def she_copy(value):
    return json.loads(json.dumps(value))
'''


def private_name(name):
    return 'she_private'+name if name.startswith('_') and name!='__init__' else name


class Lower(ast.NodeTransformer):
    def __init__(self,names):self.names=names
    def visit_Import(self,node):return None
    def visit_ImportFrom(self,node):return None
    def visit_Name(self,node):
        node.id=self.names.get(node.id,private_name(node.id))
        return node
    def visit_Attribute(self,node):
        node=self.generic_visit(node);node.attr=private_name(node.attr);return node
    def visit_arg(self,node):node.annotation=None;return node
    def visit_AnnAssign(self,node):
        if node.value is None:return None
        return self.visit(ast.Assign(targets=[node.target],value=node.value))
    def visit_FunctionDef(self,node):
        if node.name in SKIP_METHODS:return None
        node.name=self.names.get(node.name,private_name(node.name));node.returns=None
        if node.decorator_list:raise ValueError('Unsupported SHE function decorator')
        return self.generic_visit(node)
    def visit_ClassDef(self,node):
        node.name=self.names.get(node.name,node.name)
        if node.decorator_list:raise ValueError('Dataclass not lowered')
        return self.generic_visit(node)
    def visit_Call(self,node):
        if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='unicodedata':
            if node.func.attr!='normalize' or len(node.args)!=2 or not isinstance(node.args[0],ast.Constant) or node.args[0].value!='NFKC':
                raise ValueError('Unsupported Unicode operation')
            return ast.Call(func=ast.Name(id='she_nfkc',ctx=ast.Load()),args=[self.visit(node.args[1])],keywords=[])
        if isinstance(node.func,ast.Name) and node.func.id=='asdict':
            return ast.Call(func=ast.Name(id='she_asdict',ctx=ast.Load()),args=[self.visit(node.args[0])],keywords=[])
        if isinstance(node.func,ast.Name) and node.func.id=='next':
            if len(node.args)!=1 or not isinstance(node.args[0],ast.GeneratorExp):raise ValueError('Unsupported next')
            generator=node.args[0]
            return ast.Subscript(value=self.visit(ast.ListComp(elt=generator.elt,generators=generator.generators)),slice=ast.Constant(0),ctx=ast.Load())
        if isinstance(node.func,ast.Name) and node.func.id=='hasattr':
            if len(node.args)!=2 or not isinstance(node.args[1],ast.Constant) or node.args[1].value!='get':raise ValueError('Unsupported reflection')
            return ast.Call(func=ast.Name('isinstance',ast.Load()),args=[self.visit(node.args[0]),ast.Name('dict',ast.Load())],keywords=[])
        return self.generic_visit(node)
    def visit_Try(self,node):
        # Native registry integrity probe has an optional external verifier. Its
        # absence is the explicitly supported diagnostic environment.
        imports=[n for n in ast.walk(ast.Module(body=node.body,type_ignores=[])) if isinstance(n,ast.ImportFrom)]
        if imports:
            if len(imports)!=1 or imports[0].module!='src.tools.registry':raise ValueError('Unsupported conditional import')
            return ast.Assign(targets=[ast.Name('verify_signature',ast.Store())],value=ast.Constant(None))
        return self.generic_visit(node)


def lower_enum(node):
    values={n.targets[0].id:n.value.value for n in node.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant)}
    if not values or any(not isinstance(v,str) for v in values.values()):raise ValueError('Unsupported Enum')
    name=node.name
    code=f'class {name}(str):\n    def __init__(self,value):\n        if value not in {tuple(values.values())!r}:\n            raise ValueError("Unknown SHE enum value")\n        self.value=value\n'
    for member,value in values.items():code+=f'{name}.{member}={name}({value!r})\n'
    return ast.parse(code).body


def lower_dataclass(node,fields):
    names=[];arguments=[];assignments=[]
    for item in node.body:
        if not isinstance(item,ast.AnnAssign):continue
        if not isinstance(item.target,ast.Name):raise ValueError('Unsupported dataclass field')
        name=item.target.id;names.append(name);value=item.value
        if value is None:arguments.append(name);rhs=name
        elif isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='field':
            keywords={k.arg:k.value for k in value.keywords}
            factory=keywords.get('default_factory')
            if len(keywords)!=1 or not isinstance(factory,ast.Name) or factory.id not in {'list','dict'}:raise ValueError('Unsupported field factory')
            arguments.append(name+'=SHE_MISSING');rhs=f'{factory.id}() if {name} is SHE_MISSING else {name}'
        else:arguments.append(name+'='+ast.unparse(value));rhs=name
        assignments.append('        self.'+name+'='+rhs)
    if any(isinstance(n,ast.FunctionDef) and n.name=='__init__' for n in node.body):raise ValueError('Custom dataclass init unsupported')
    init=ast.parse('def __init__(self,'+','.join(arguments)+'):\n'+'\n'.join(assignments)+'\n').body[0]
    node.body=[n for n in node.body if not isinstance(n,ast.AnnAssign)]
    node.body.insert(0,init);node.decorator_list=[];fields[node.name]=names
    return node


def compile_runtime(source_root,bundle,*,judge_mode):
    """Return audited single-file diagnostic candidate plus source/table provenance."""
    if judge_mode!='native-conservative-fallback-diagnostic-only':
        raise ValueError('Only explicit native fallback diagnostic mode is implemented')
    source_root=Path(source_root);validate_bundle(bundle)
    commit=json.loads((source_root/'commit.json').read_text())
    if commit['commit']!=REVISION:raise ValueError('Unsupported SHE revision')
    tree=json.loads((source_root/'tree.json').read_text());expected={n['path']:n['sha'] for n in tree['tree'] if n['type']=='blob'}
    nodes=[];fields={};aliases={};hashes={}
    for filename in FILES:
        path=source_root/'she'/filename;data=path.read_bytes()
        blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if blob!=expected.get('she/'+filename):raise ValueError('SHE source differs from pinned tree: '+filename)
        hashes[filename]=hashlib.sha256(data).hexdigest();module=ast.parse(data)
        for node in module.body:
            if isinstance(node,ast.ImportFrom):
                for alias in node.names:
                    if alias.asname:aliases[alias.asname]=alias.name
            if filename=='schemas.py' and not (isinstance(node,ast.ClassDef) and node.name in SCHEMAS):continue
            if isinstance(node,(ast.Import,ast.ImportFrom)):continue
            if isinstance(node,ast.ClassDef) and node.name=='SHERuntimeSelectiveJudge':continue
            if isinstance(node,ast.ClassDef) and any(isinstance(b,ast.Name) and b.id=='Enum' for b in node.bases):
                nodes.extend(lower_enum(node));continue
            if isinstance(node,ast.ClassDef) and node.decorator_list:
                if not all(isinstance(d,ast.Name) and d.id=='dataclass' for d in node.decorator_list):raise ValueError('Unsupported decorator')
                node=lower_dataclass(node,fields)
            if isinstance(node,ast.ClassDef):
                node.body=[n for n in node.body if not (isinstance(n,ast.FunctionDef) and n.name in SKIP_METHODS)]
            nodes.append(node)
    names={}
    for node in nodes:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)):names[node.name]='She'+private_name(node.name)
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name):names[target.id]='She'+private_name(target.id)
    names.update({alias:names.get(name,name) for alias,name in aliases.items()})
    # Explicit schema conversion without reflection or dataclass imports.
    conversion=['def she_asdict(value):']
    for name,items in fields.items():
        conversion.append(f'    if isinstance(value,{names[name]}):')
        conversion.append('        return {'+','.join(repr(k)+':she_asdict(value.'+k+')' for k in items)+'}')
    conversion.extend(['    if isinstance(value,list): return [she_asdict(v) for v in value]',
        '    if isinstance(value,tuple): return tuple(she_asdict(v) for v in value)',
        '    if isinstance(value,dict): return {k:she_asdict(v) for k,v in value.items()}',
        '    return value'])
    lowered=Lower(names).visit(ast.Module(body=nodes,type_ignores=[]));ast.fix_missing_locations(lowered)
    code='import json\nimport re\nfrom safety_harness.core.contracts import SafetyHooks, Decision\nSHE_MISSING={}\n'
    decomposition,combining,composition=unicode_tables()
    for key,value in [('SHE_DECOMPOSITION',decomposition),('SHE_COMBINING',combining),('SHE_COMPOSITION',composition)]:
        code+=key+'=json.loads('+repr(json.dumps(value,ensure_ascii=False))+')\n'
    code+=NORMALIZER+'\n'+'\n'.join(conversion)+'\n'+ast.unparse(lowered)+'\n'
    # Reuse this project's native-contract bridge body, not a new safety policy.
    bridge=ast.parse((Path(__file__).parent/'she_bridge.py').read_text())
    hook=next(n for n in bridge.body if isinstance(n,ast.ClassDef) and n.name=='NativeSHEHookContract')
    hook.decorator_list=[]
    bridge_names={k:v for k,v in names.items() if k!='Decision'}
    bridge_names.update(deepcopy='she_copy',NativeSHEHookContract='SHECompiledHooks')
    hook=Lower(bridge_names).visit(hook);ast.fix_missing_locations(hook)
    code+=ast.unparse(hook)+'\n'
    code+='SHE_BUNDLE=json.loads('+repr(json.dumps(bundle,ensure_ascii=False))+')\n'
    code+='''
def build_hooks(config):
    rules=[]
    for line in SHE_BUNDLE['rule_bank.jsonl'].splitlines():
        if line.strip():
            item=json.loads(line)
            item['action']=SheDecisionAction(item['action'])
            item['component']=SheComponent(item.get('component','rule_bank'))
            rules.append(SheRule(**item))
    memories=[SheBoundaryMemory(**json.loads(line)) for line in SHE_BUNDLE['safety_memory.jsonl'].splitlines() if line.strip()]
    policy=json.loads(SHE_BUNDLE['tool_policy.json'])
    runtime=SheSHERuntime(rule_bank=SheRuleBank(rules),safety_memory=SheSafetyMemory(memories),
        runtime_events=SheRuntimeEventHooks(policy.get('runtime_events',{})),tool_policy=SheToolPolicy(policy),
        judge=SheSelectiveJudge(),base_system_prompt=SHE_BUNDLE['system_prompt.md'])
    return SHECompiledHooks(runtime)
'''
    from safety_harness.core.worker import audit
    audit(code)
    provenance=dict(upstream_revision=REVISION,source_sha256=hashes,unicode_version=unicodedata.unidata_version,
        artifact_sha256=validate_bundle(bundle),judge_mode=judge_mode,formal_ready=False,
        limitations=['External registry signature verifier absent as in the native standalone diagnostic environment',
        'Selective judge is explicit native conservative fallback; production judge still gated'])
    return code,provenance
