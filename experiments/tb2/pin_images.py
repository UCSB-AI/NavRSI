"""Resolve public Docker Hub tags to immutable linux/amd64 manifests; no pulls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ACCEPT = ', '.join(['application/vnd.oci.image.index.v1+json',
    'application/vnd.docker.distribution.manifest.list.v2+json',
    'application/vnd.oci.image.manifest.v1+json',
    'application/vnd.docker.distribution.manifest.v2+json'])


def resolve(image):
    repository, tag = image.rsplit(':', 1)
    if '/' not in repository:
        repository = 'library/' + repository
    # Anonymous short-lived pull token stays in memory and never enters artifacts.
    with urlopen('https://auth.docker.io/token?service=registry.docker.io&scope=repository:' + repository + ':pull', timeout=60) as response:
        token = json.load(response)['token']
    def fetch(reference):
        req = Request(f'https://registry-1.docker.io/v2/{repository}/manifests/{reference}',
                      headers={'Authorization': 'Bearer ' + token, 'Accept': ACCEPT})
        with urlopen(req, timeout=60) as response:
            raw = response.read()
            digest = 'sha256:' + hashlib.sha256(raw).hexdigest()
            if response.headers.get('Docker-Content-Digest', digest) != digest:
                raise ValueError('Registry digest mismatch')
            return digest, json.loads(raw)
    index_digest, manifest = fetch(tag)
    digest = index_digest
    if 'manifests' in manifest:
        matches = [row for row in manifest['manifests'] if row.get('platform', {}).get('os') == 'linux'
                   and row.get('platform', {}).get('architecture') == 'amd64']
        if len(matches) != 1:
            raise ValueError('Expected exactly one linux/amd64 image')
        digest, manifest = fetch(matches[0]['digest'])
        if digest != matches[0]['digest']:
            raise ValueError('Platform digest mismatch')
    return dict(original=image, image=repository + '@' + digest, index_digest=index_digest,
                config_digest=manifest['config']['digest'], platform='linux/amd64',
                compressed_bytes=sum(layer['size'] for layer in manifest['layers']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(args.manifest.read_text())
    images = sorted({row['original_image'] for ident, row in corpus['public_metadata'].items()
                     if ident not in corpus['exclusions']})
    with ThreadPoolExecutor(max_workers=4) as pool:
        resolved = dict(zip(images, pool.map(resolve, images)))
    tasks = {ident: resolved[row['original_image']] for ident, row in corpus['public_metadata'].items()
             if ident not in corpus['exclusions']}
    args.output.write_text(json.dumps(dict(corpus_revision=corpus['revision'], tasks=tasks), indent=2, sort_keys=True) + '\n')
