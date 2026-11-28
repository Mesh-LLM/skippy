"""Independently verify final client qualification, including raw evidence on both roles."""

import os
from pathlib import Path

from .ci_artifacts import write_json
from .inference_client_final import summarize
from .inference_client_raw import audit_role
from .inference_client_report import render
from .inference_paired_collect import arm_archives
from .inference_peer_evidence import overlap
from .inference_throughput import fetch_artifact, successful_run


def collect_final(pilot, job, row, candidate, baseline, output):
    leader_run = successful_run(job, candidate)
    evidence = fetch_artifact(pilot, leader_run, 'client-final.json')
    if (evidence['source_sha'] != candidate or evidence['baseline_sha'] != baseline
            or evidence['configuration'] != row['id']):
        raise ValueError('final client receipt source/configuration mismatch')
    write_json(output / (row['id'] + '-client-unverified.json'), evidence)
    # This also enforces the registered acquisition/power fence before accepting results.
    summary = summarize(evidence)
    if evidence.get('summary') != summary:
        raise ValueError('final client verdict differs from independently reconstructed decision')
    roles = {'leader': job}
    if row['mode'] == 'split':
        formation = pilot.api('GET', '/v1/formations/' + job['formation_id'])
        members = formation['members']
        if (formation['id'] != job['formation_id'] or formation['status'] != 'succeeded'
                or len(members) != 2 or {m['role'] for m in members} != {'leader', 'worker'}
                or any(m['status'] != 'succeeded' for m in members)):
            raise ValueError('final client requires its own successful atomic split formation')
        roles = {m['role']: pilot.api('GET', '/v1/jobs/' + m['job_id']) for m in members}
        if roles['leader']['id'] != job['id']:
            raise ValueError('final client formation leader mismatch')
        overlap(roles['leader'], roles['worker'])
        for member in members:
            native = roles[member['role']]
            if (native['id'] != member['job_id'] or native['formation_id'] != formation['id']
                    or successful_run(native, candidate) != member['run_id']
                    or native['runs'][-1]['machine_node'] != member['node']):
                raise ValueError('final client formation attempt/placement mismatch')
    runs = {role: successful_run(native, candidate) for role, native in roles.items()}
    placements = {p['role']: p for p in evidence['placements']}
    reserved = evidence['registration']['configurations'][row['id']]['reserved_nodes']
    rosters, audited = {}, {}
    for role, native in roles.items():
        place = placements[role]
        if (native['machine']['node'] != reserved[role]
                or native['machine']['host']['hostname'] != place['hostname']
                or place['node'] != (native['machine']['node'] if row['mode'] == 'split' else place['hostname'])):
            raise ValueError('final client placement differs from its actual reserved machine')
        rosters[role] = arm_archives(pilot, runs[role], evidence['runs'])
        write_json(output / (row['id'] + '-archives-' + role + '.json'), rosters[role])
        audited[role] = audit_role(pilot, native, runs[role], evidence, role, rosters[role], output, runs)
    if row['mode'] == 'split' and any(a['split_admissions_sha256'] != b['split_admissions_sha256']
                                     for a, b in zip(audited['leader'], audited['worker'])):
        raise ValueError('final leader/worker native admission digests differ')
    receipt = {**evidence, 'summary': summary, 'job_id': job['id'], 'run_ids': runs,
               'archives_by_role': rosters, 'independent_raw_audit': 'verified'}
    write_json(output / (row['id'] + '-client-final.json'), receipt)
    report = render(receipt)
    (output / (row['id'] + '-comparison.md')).write_text(report)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a') as stream:
            stream.write(report)
    if summary['claim_verdict'] != 'PASS':
        raise ValueError('final client performance ' + summary['claim_verdict'] + '; see retained comparison')
    return receipt
