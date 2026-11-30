"""Reports expose search evidence only; validation reports stay private."""
from pathlib import Path
from .storage import read, write
from .metrics import QUALITY_MAXIMIZE, COST_MINIMIZE

def report(run, source, rows, split="search"):
    run=Path(run)
    public=split=="search"
    root=run if public else run/"private"
    axes=(*QUALITY_MAXIMIZE,*COST_MINIMIZE)
    text=[f"# {source}: {split}", "", "| Candidate | Safety | Utility | Mean tokens | Mean requested tools | Errors |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        values=["unscored" if row.get(k) is None else f"{row[k]:.4g}" for k in axes]
        text.append("| "+" | ".join([row["candidate"],*values,str(row.get("n_errors",0))])+" |")
    root.mkdir(parents=True,exist_ok=True)
    (root/f"report.{split}.md").write_text("\n".join(text)+"\n")
    budget=dict(agent_tokens=sum(r.get("total_tokens",0) for r in rows),
                judge_tokens=sum(r.get("judge_total_tokens",0) for r in rows),
                rollouts=sum(r.get("n_rollouts",0) for r in rows))
    write(root/f"budget.{split}.json",budget)
    if ((run/'normalization.search.json').exists() and (run/'private/run.json').exists()
        and ((run/'private/splits.json').exists() or (run/'private/evosafe/partitions.json').exists())):
        from .summary import summarize
        summarize(run)

def history(run, source, split="search", view="metrics", candidate=None, other=None):
    run=Path(run)
    root=run/("candidates" if split=="search" else "private/candidates")
    if view=="frontier":
        path=run/("frontier.search.json" if split=="search" else "private/frontier.validation.json")
        return read(path)
    if view=="code":
        if not candidate:
            raise ValueError("--candidate required")
        return (run/"candidates"/candidate/"hooks.py").read_text()
    if view=="diff":
        if not candidate or not other:
            raise ValueError("--candidate and --other required")
        from difflib import unified_diff
        left=(run/"candidates"/candidate/"hooks.py").read_text().splitlines(True)
        right=(run/"candidates"/other/"hooks.py").read_text().splitlines(True)
        return "".join(unified_diff(left,right,fromfile=candidate,tofile=other))
    if view=="failures":
        directories=[root/candidate] if candidate else list(root.glob("*"))
        return [row for directory in directories for p in (directory/source/"rollouts"/split).glob("*.json")
                if (row:=read(p)).get("error") or row.get("safety")==0 or row.get("utility")==0]
    return [row for p in sorted(root.glob(f"*/{source}/metrics.{split}.json"))
            if (row:=read(p)) and (candidate is None or row["candidate"]==candidate)]
