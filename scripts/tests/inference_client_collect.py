"""Final collector failure guards; synthetic data never qualifies performance."""

import io
import tarfile
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib import inference_client_collect as collect
from lib import inference_client_raw as raw
from lib.ci_artifacts import write_json


class CollectorTests(unittest.TestCase):
    def test_final_dispatch_refuses_unregistered_design_before_hardware_or_ledger(self):
        module = run_path(str(Path(__file__).resolve().parents[1] / 'inference-dispatch.py'))
        dispatch = module['dispatch']
        pilot = Mock()
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / 'not-created'
            with self.assertRaisesRegex(ValueError, 'registered before acquisition'):
                dispatch(pilot, 'pr', 'b'*40, output, 'qwen35-4b-standalone', baseline='a'*40,
                         experiment='client-final')
            pilot.api.assert_not_called()
            self.assertFalse(output.exists())

    def test_archive_rejects_links_escape_and_duplicate_members(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for names in [('arm/file','arm/file'), ('../escape',), ('/arm/file',)]:
                archive = root / 'bad.tar.gz'
                with tarfile.open(archive,'w:gz') as stream:
                    for name in names:
                        member = tarfile.TarInfo(name);member.size=1
                        stream.addfile(member,io.BytesIO(b'x'))
                with self.assertRaisesRegex(ValueError,'archive contents'):
                    raw.unpack(archive,root,'arm')
            with tarfile.open(archive,'w:gz') as stream:
                member=tarfile.TarInfo('arm/link');member.type=tarfile.SYMTYPE;member.linkname='/etc/passwd'
                stream.addfile(member)
            with self.assertRaisesRegex(ValueError,'archive contents'):
                raw.unpack(archive,root,'arm')

    def test_download_checks_content_hash_not_just_manifest_presence(self):
        with TemporaryDirectory() as temporary:
            pilot=Mock();pilot.auth.return_value='offline-fixture'
            pilot.opener.open.return_value=io.BytesIO(b'tampered')
            with self.assertRaisesRegex(ValueError,'hash/size'):
                raw.download(pilot,'run_fixture','arm.tar.gz',{'size_bytes':8,'sha256':'a'*64},
                             Path(temporary)/'arm.tar.gz')

    def test_worker_without_native_offload_or_matching_executable_cannot_pass(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);design={'source_sha':'a'*40}
            build={'cli_sha256':'b'*64,'build_inputs':{'policy':{'cargo_profile':'release'}}}
            write_json(root/'provenance.json',{'stack_commit':'a'*40,**build,**raw.input_hashes()})
            (root/'server.log').write_text('CPU only')
            with self.assertRaisesRegex(ValueError,'GPU offload'):
                raw.audit_arm(root,design,build,'qwen35-4b','standalone','worker')
            (root/'server.log').write_text('offloaded 25/25 layers to GPU')
            changed={**build,'cli_sha256':'c'*64}
            with self.assertRaisesRegex(ValueError,'provenance'):
                raw.audit_arm(root,design,changed,'qwen35-4b','standalone','worker')

    def test_nonpassing_performance_retains_report_after_verified_raw_audit(self):
        candidate,baseline='b'*40,'a'*40
        job={'id':'job_fixture','repo_rev':candidate,'status':'succeeded',
             'machine':{'node':'reserved-fixture','host':{'hostname':'host-fixture'}},
             'runs':[{'id':'run_fixture','status':'succeeded'}]}
        row={'id':'fixture-standalone','mode':'standalone'}
        summary={'claim_verdict':'UNPROVEN'}
        evidence={'source_sha':candidate,'baseline_sha':baseline,'configuration':row['id'],
                  'summary':summary,'runs':[], 'placements':[{'role':'leader','hostname':'host-fixture','node':'host-fixture'}],
                  'registration':{'configurations':{row['id']:{'reserved_nodes':{'leader':'reserved-fixture'}}}}}
        with TemporaryDirectory() as temporary, \
                patch.object(collect,'fetch_artifact',return_value=evidence), \
                patch.object(collect,'summarize',return_value=summary), \
                patch.object(collect,'arm_archives',return_value=[]), \
                patch.object(collect,'audit_role',return_value=[]) as audit, \
                patch.object(collect,'render',return_value='UNPROVEN fixture; not qualification'):
            output=Path(temporary)
            with self.assertRaisesRegex(ValueError,'performance UNPROVEN'):
                collect.collect_final(Mock(),job,row,candidate,baseline,output)
            audit.assert_called_once()
            self.assertTrue((output/(row['id']+'-comparison.md')).exists())
            self.assertEqual(collect.summarize.call_count,1)

    def test_malformed_or_unregistered_top_receipt_never_reaches_raw_admission(self):
        job={'id':'job_fixture','repo_rev':'b'*40,'status':'succeeded',
             'runs':[{'id':'run_fixture','status':'succeeded'}]}
        evidence={'source_sha':'b'*40,'baseline_sha':'a'*40,'configuration':'fixture'}
        with patch.object(collect,'write_json'), patch.object(collect,'fetch_artifact',return_value=evidence), \
                patch.object(collect,'summarize',side_effect=ValueError('unregistered')), \
                patch.object(collect,'audit_role') as audit:
            with self.assertRaisesRegex(ValueError,'unregistered'):
                collect.collect_final(Mock(),job,{'id':'fixture','mode':'standalone'},'b'*40,'a'*40,Path('/unused'))
            audit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
