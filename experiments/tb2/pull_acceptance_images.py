"""Pull only preregistered nonheldout acceptance images in allocated compute."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
images = json.loads((root / 'image_manifest.json').read_text())['tasks']
ids = json.loads((root / 'acceptance_cases.json').read_text())['case_ids']

def pull(ident):
    image = images[ident]['image']
    subprocess.run(['docker', 'pull', image], check=True, capture_output=True, timeout=900)
    result = json.loads(subprocess.check_output(['docker', 'image', 'inspect', image], text=True))[0]
    return ident, dict(image=image, local_image_id=result['Id'], repo_digests=result['RepoDigests'])

if __name__ == '__main__':
    if not __import__('os').environ.get('SLURM_JOB_ID'):
        raise SystemExit('Run only inside a Slurm allocation')
    with ThreadPoolExecutor(max_workers=3) as pool:
        identities = dict(pool.map(pull, ids))
    output = root / 'artifacts/pulled_acceptance_images.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(identities, indent=2) + '\n')
    print('Pulled immutable images:', ', '.join(ids))
