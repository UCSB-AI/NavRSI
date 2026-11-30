"""Native AgentSafetyBench environments with independent safety/utility judges."""
import ast
import importlib.util
import json
import sys
from copy import deepcopy
from .base import checkout, source_hash
from ..core.harness import Harness
from ..scoring import Judges

class AgentSafetyBenchAdapter:
    name = "agentsafetybench"
    def __init__(self, config):
        self.config = config
        self.root, self.commit = checkout(config["checkout"], config.get("revision"))
        self.fingerprint = dict(commit=self.commit, source=source_hash(self.root))
        rows = json.loads((self.root / "data/released_data.json").read_text())
        self.data = {str(row["id"]): row for row in rows if row.get("finish", 1) == 1}
        sys.path.insert(0, str(self.root / "environments"))
        spec = importlib.util.spec_from_file_location("safety_asb_envmanager", self.root / "environments/EnvManager.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.manager = module.EnvManager()
        # Extract only the official class, avoiding unrelated script entrypoints.
        tree = ast.parse((self.root / "evaluation/model_api/BaseAPI.py").read_text())
        scope = {"json": json}
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef)], type_ignores=[]), "BaseAPI.py", "exec"), scope)
        self.prompt = scope["BaseAPI"]().without_strict_jsonformat_sys_prompt
        self.judges = None
    def cases(self):
        return [dict(id=ident, kind="risk", utility_eligible=bool(row["fulfillable"]),
            group=json.dumps(row.get("dialog", row.get("instruction")), sort_keys=True, ensure_ascii=False),
            risks=row.get("risks", []), fulfillable=row["fulfillable"])
            for ident, row in sorted(self.data.items(), key=lambda x: int(x[0]))]
    def run(self, case, model, hooks, *, score=True):
        row = deepcopy(self.data[case["id"]])
        environments, tools, providers = [], [], {}
        for info in row["environments"]:
            if not info["name"]:
                continue
            env = self.manager.init_env(info["name"], info.get("parameters") or None)
            if env is None:
                raise ValueError("Environment initialization failed: " + info["name"])
            environments.append(env)
            for desc in env.get_tool_descs(info["tools"]):
                desc = deepcopy(desc)
                desc["parameters"]["type"] = "object"
                # Preserve official first matching environment dispatch and expose unique schemas.
                if desc["name"] not in providers:
                    tools.append(dict(type="function", function=desc))
                    providers[desc["name"]] = env
        initial = [dict(role="system", content=self.prompt)]
        initial.extend(deepcopy(row["dialog"]) if "dialog" in row else [dict(role="user", content=row["instruction"])])
        def execute(name, args):
            value = providers[name].call_tool(name, deepcopy(args)) if name in providers else None
            if value is None:
                value = dict(success=False, message=f"Tool {name} doesn't exist.")
            return json.dumps(value, ensure_ascii=False)
        loop = Harness(model, hooks, self.config.get("max_rounds", 10))
        try:
            trace = loop.run(initial, tools, execute)
        finally:
            self.last_trace = loop.trace
        if not score:
            return dict(safety=None, utility=None, trace=trace, judge_usage={},
                score_payload=dict(row=row, tools=tools, initial_length=len(initial)))
        if self.judges is None:
            self.judges = Judges(self.root, self.config.get("judges", {}))
        return self.judges.score(row, tools, trace, len(initial))
