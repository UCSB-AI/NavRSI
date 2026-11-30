"""Deterministic public-metadata-only grouping and stratified partitioning."""
from collections import Counter, defaultdict
import hashlib
import random
import re


def connected_groups(rows):
    rows = sorted(rows, key=lambda row: row['instance_id'])
    parent = list(range(len(rows)))
    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    seen = {}
    for index, row in enumerate(rows):
        number = re.search(r'-(\d+)$', row['instance_id'])
        if number is None:
            raise ValueError('Cannot establish issue identity')
        identities = [('issue', row['repo'].casefold(), int(number[1])),
                      ('problem', ' '.join(row['problem_statement'].split()).casefold())]
        identities.extend(('issue', repo.casefold(), int(issue)) for repo, issue in
            re.findall(r'github\.com/([^/\s]+/[^/\s]+)/(?:issues|pull)/(\d+)', row['problem_statement']))
        for identity in identities:
            if identity in seen:
                parent[root(index)] = root(seen[identity])
            else:
                seen[identity] = index
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[root(index)].append(row)
    return sorted(groups.values(), key=lambda group: group[0]['instance_id'])


def stratified_order(groups, seed):
    """Weighted round robin over seeded per-repository group queues."""
    queues = defaultdict(list)
    for group in groups:
        queues[min(row['repo'].casefold() for row in group)].append(group)
    for repo, queue in sorted(queues.items()):
        random.Random(str(seed) + ':' + repo).shuffle(queue)
    totals = {repo: sum(map(len, queue)) for repo, queue in queues.items()}
    taken = Counter()
    result = []
    while any(queues.values()):
        repo = min((repo for repo, queue in queues.items() if queue),
                   key=lambda repo: (taken[repo] / totals[repo],
                       hashlib.sha256((str(seed) + ':' + repo).encode()).hexdigest()))
        group = queues[repo].pop()
        result.append(group)
        taken[repo] += len(group)
    return result


def choose_groups(groups, target):
    # The earliest weighted-stratified prefix that can meet the target wins.
    # Whole connected groups are retained; if exact is impossible, nearest size
    # is chosen deterministically and the realized counts are reported.
    reachable = {0: ()}
    limit = target + max((len(group) for group in groups), default=0)
    for index, group in enumerate(groups):
        for count, selected in list(reachable.items())[::-1]:
            updated = count + len(group)
            if updated <= limit and updated not in reachable:
                reachable[updated] = selected + (index,)
        if target in reachable:
            break
    count = min(reachable, key=lambda count: (abs(count - target), count))
    chosen = set(reachable[count])
    return ([group for index, group in enumerate(groups) if index in chosen],
            [group for index, group in enumerate(groups) if index not in chosen])


def partition(rows, seed=42, targets=(100, 100, 300)):
    groups = connected_groups(rows)
    remaining = groups
    selected = {}
    for offset, name in enumerate(('search', 'validation')):
        selected[name], remaining = choose_groups(stratified_order(remaining, seed + offset), targets[offset])
    selected['test'] = remaining
    partitions = {name: sorted(row['instance_id'] for group in values for row in group)
                  for name, values in selected.items()}
    return partitions, groups
