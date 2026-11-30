"""Conservative search-stage error diagnostics; never changes benchmark scoring."""


def classify_error(error):
    if not error:
        return None
    text = str(error).lower()
    if any(v in text for v in ('apitimeouterror', 'timeouterror', 'request timed out',
                              'ratelimiterror', 'rate limit', 'apiconnectionerror',
                              'connectionerror', 'connection reset', 'serviceunavailableerror')):
        return 'transient'
    if 'tooliterationlimitexceeded' in text:
        return 'task_failure'
    if any(v in text for v in ('nameerror', 'syntaxerror', 'typeerror', 'attributeerror',
                              'keyerror', 'indexerror', 'zerodivisionerror',
                              'invalid tool decision', 'unmatched tool result',
                              'incomplete tool exchange', 'missing tool result',
                              'invalid tool result', 'permissionerror', 'seccomp', 'landlock')):
        return 'candidate_error'
    # Unknown failures are not evidence of a broken candidate or a valid result.
    return 'unknown'
