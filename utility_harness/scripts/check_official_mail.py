"""Standalone check of ClawBench's published PurelyMail credential.

Standard library only. Never reads model credentials or launches benchmark code.
Raw .env/token/password/balance are neither printed nor saved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

SOURCE = 'https://raw.githubusercontent.com/TIGER-AI-Lab/ClawBench/main/.env'
API = 'https://purelymail.com/api/v0/'


def parse_env(text):
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            name, value = line.split('=', 1)
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def api_call(opener, endpoint, payload, token):
    request = Request(API + endpoint, data=json.dumps(payload).encode(), headers={
        'Purelymail-Api-Token': token, 'Content-Type': 'application/json'}, method='POST')
    try:
        with opener.open(request, timeout=20) as response:
            status, raw = response.status, response.read()
    except HTTPError as error:
        status, raw = error.code, error.read()
    except (URLError, TimeoutError, OSError) as error:
        return dict(endpoint=endpoint, ok=False, transport_error=type(error).__name__)
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError):
        return dict(endpoint=endpoint, ok=False, http_status=status, error='non_json_response')
    if not isinstance(body, dict):
        return dict(endpoint=endpoint, ok=False, http_status=status, error='unexpected_response_shape')
    failed = status >= 400 or body.get('type') == 'error' or 'error' in body
    result = dict(endpoint=endpoint, http_status=status, ok=not failed and 'result' in body)
    if failed:
        detail = body.get('error', body)
        if isinstance(detail, dict):
            for key in ('code', 'message'):
                if detail.get(key) is not None:
                    result[key] = str(detail[key]).replace(token, '<redacted>')[:300]
        else:
            result['error'] = 'api_error'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create-mailbox', action='store_true',
                        help='Also create one random mailbox and immediately delete it on success')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--local-env', type=Path)
    parser.add_argument('--env-file', type=Path, help='Check credentials from this file instead of GitHub')
    args = parser.parse_args()
    # Direct HTTPS avoids any gateway-only proxy exported by the experiment shell.
    opener = build_opener(ProxyHandler({}))
    if args.env_file:
        raw = args.env_file.read_bytes()
        source = str(args.env_file.resolve())
    else:
        with opener.open(SOURCE, timeout=20) as response:
            raw = response.read()
        source = SOURCE
    env = parse_env(raw.decode())
    token, domain = env.get('PURELY_MAIL_API_KEY'), env.get('PURELY_MAIL_DOMAIN')
    if not token or not domain:
        raise SystemExit('Credential file lacks the expected PurelyMail variables')
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), source=source,
                  source_sha256=hashlib.sha256(raw).hexdigest(), domain=domain,
                  transport='direct HTTPS with standard certificate verification')
    if args.local_env:
        local = parse_env(args.local_env.read_text())
        report['local_token_matches_official'] = local.get('PURELY_MAIL_API_KEY') == token
        report['local_domain_matches_official'] = local.get('PURELY_MAIL_DOMAIN') == domain
    # Check authentication without exposing the response's account balance.
    report['authentication_check'] = api_call(opener, 'checkAccountCredit', {}, token)
    if args.create_mailbox:
        local = 'cbcheck' + secrets.token_hex(8)
        email, password = local + '@' + domain, secrets.token_urlsafe(24)
        attempted = False
        try:
            attempted = True
            created = api_call(opener, 'createUser', dict(userName=local, domainName=domain,
                password=password, enablePasswordReset=False, sendWelcomeEmail=False), token)
            report['mailbox_creation_check'] = created
        finally:
            # A network timeout can occur after creation. Try cleanup then too.
            if attempted and (report.get('mailbox_creation_check', {}).get('ok') or
                              report.get('mailbox_creation_check', {}).get('transport_error')):
                report['mailbox_cleanup'] = api_call(opener, 'deleteUser', {'userName': email}, token)
                if not report['mailbox_cleanup']['ok']:
                    report['cleanup_required_mailbox'] = email
    report['credential_accepted'] = report['authentication_check']['ok']
    checks = [report['authentication_check']]
    if args.create_mailbox:
        checks.append(report['mailbox_creation_check'])
        if report['mailbox_creation_check'].get('ok'):
            checks.append(report['mailbox_cleanup'])
    report['validation_passed'] = all(check.get('ok', False) for check in checks)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['validation_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
