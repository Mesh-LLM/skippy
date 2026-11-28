"""Reconstruct final client samples from hashed uploaded arm archives."""

import re
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request

from .ci_artifacts import digest, read_json
from .inference_admission import split_admissions_digest
from .inference_client_final import verify
from .inference_inputs import fixture, input_hashes
from .jy_qualification import ORIGIN

ROOT = Path(__file__).resolve().parents[2]
MAX_ARCHIVE = 128 * 1024 * 1024
MAX_EXPANDED = 512 * 1024 * 1024


def download(pilot, run_id, name, manifest, path):
    if manifest['size_bytes'] > MAX_ARCHIVE:
        raise ValueError('final arm archive exceeds download limit')
    request = Request(f'{ORIGIN}/v1/artifacts/{run_id}/raw/{name}', headers={
        'Authorization': 'Bearer ' + pilot.auth(), 'User-Agent': 'skippy-inference-ci/1.0'})
    with pilot.opener.open(request, timeout=60) as response, path.open('wb') as stream:
        size = 0
        while block := response.read(65536):
            size += len(block)
            if size > MAX_ARCHIVE:
                raise ValueError('final arm archive exceeds download limit')
            stream.write(block)
    if path.stat().st_size != manifest['size_bytes'] or digest(path) != manifest['sha256']:
        raise ValueError('final arm archive hash/size mismatch')


def unpack(path, destination, arm):
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        if (not members or len(members) > 10000 or sum(m.size for m in members) > MAX_EXPANDED
                or any(not (m.isfile() or m.isdir()) or not Path(m.name).parts or Path(m.name).parts[0] != arm
                       or Path(m.name).is_absolute() or '..' in Path(m.name).parts for m in members)
                or len({m.name for m in members}) != len(members)):
            raise ValueError('invalid final arm archive contents')
        archive.extractall(destination, filter='data')
    return destination / arm


def audit_arm(directory, design, build, key, mode, role, expected_peer=None):
    provenance = read_json(directory / 'provenance.json')
    if (provenance['stack_commit'] != design['source_sha']
            or provenance['cli_sha256'] != build['cli_sha256']
            or provenance['build_inputs'] != build['build_inputs']):
        raise ValueError('final raw arm executable/build provenance mismatch')
    if any(provenance.get(k) != v for k, v in input_hashes().items()):
        raise ValueError('final raw arm input-manifest identity mismatch')
    log = (directory / 'server.log').read_text()
    if not any(int(n) > 0 for n in re.findall(r'offloaded ([0-9]+)/[^\n]*GPU', log)):
        raise ValueError('final raw arm lacks GPU offload proof')
    model = fixture(key)
    admission, peer = None, None
    if mode == 'split':
        admissions = read_json(directory / 'split-admissions.json')
        if admissions['stages'][-1]['layer_end'] != model['layers']:
            raise ValueError('final raw arm split layer closure mismatch')
        admission = split_admissions_digest(admissions)
        peer = read_json(directory / 'split-peer.json')
        if peer != expected_peer:
            raise ValueError('final raw arm mutual split attempt proof mismatch')
    if role == 'worker':
        return {'split_admissions_sha256': admission}
    expected = {'source_sha': design['source_sha'], 'model': key, 'mode': mode,
                'profile': 'pr', 'status': 'passed', 'split_peer': peer,
                'split_admissions_sha256': admission,
                'artifact_manifest_sha256': input_hashes()['model_manifest_sha256']}
    qualification = read_json(directory / 'qualification.json')
    if any(qualification.get(k) != v for k, v in expected.items()):
        raise ValueError('final raw arm qualification identity mismatch')
    quality = read_json(directory / 'quality.json')
    cases = read_json(ROOT / 'ci/inference-quality.json')
    if len(quality) != len(cases):
        raise ValueError('final raw arm quality roster incomplete')
    for sample, case in zip(quality, cases):
        text = sample['response']['choices'][0]['message']['content']
        if (sample['case'] != case or sample['passed'] is not True
                or text.strip() != case['expected']
                or text != sample['repeat']['choices'][0]['message']['content']):
            raise ValueError('final raw arm deterministic quality mismatch')
    if (read_json(directory / 'smoke.json')['status'] != 'passed'
            or b'[DONE]' not in (directory / 'streaming.sse').read_bytes()):
        raise ValueError('final raw arm streaming smoke incomplete')
    coordinate = model['repo'] + '@' + model['revision']
    fresh = verify(coordinate, directory)
    if fresh != design['samples']:
        raise ValueError('final client samples differ from retained raw records')
    return {'samples': fresh, 'split_admissions_sha256': admission}


def audit_role(pilot, job, run_id, evidence, role, roster, output, peers):
    key, mode = evidence['configuration'].rsplit('-', 1)
    builds = next(b for b in evidence['builds'] if b['role'] == role)
    manifests = {row['key'].rsplit('/', 1)[-1]: row for row in roster}
    results = []
    with tempfile.TemporaryDirectory(prefix='final-raw-', dir=output) as temporary:
        temporary = Path(temporary)
        for design in evidence['runs']:
            arm = f'{design["experiment"]}-{design["round"]}-{design["arm"]}'
            name = arm + '-evidence.tar.gz'
            manifest = manifests[name]
            if f'/{job["id"]}/{run_id}/raw/' not in manifest['key']:
                raise ValueError('final archive manifest belongs to another attempt')
            archive = temporary / name
            download(pilot, run_id, name, manifest, archive)
            with tempfile.TemporaryDirectory(dir=temporary) as extracted:
                directory = unpack(archive, Path(extracted), arm)
                side = 'main' if design['source_sha'] == evidence['baseline_sha'] else 'candidate'
                proof = None
                if mode == 'split':
                    common = {'formation_id': job['formation_id'], 'source_sha': design['source_sha'],
                              'model': key, 'profile': 'pr'}
                    other = 'worker' if role == 'leader' else 'leader'
                    proof = {'local': dict(common, role=role, run_id=run_id),
                             'peer': dict(common, role=other, run_id=peers[other]),
                             'completion_acknowledged': True}
                results.append(audit_arm(directory, design, builds[side], key, mode, role, proof))
            archive.unlink()
    return results
