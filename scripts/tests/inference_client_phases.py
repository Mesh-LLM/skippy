"""Offline host-phase capture guards; no native or hardware qualification."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lib import inference_client_phases as phases
from lib.ci_artifacts import write_json


class PhaseTests(unittest.TestCase):
    def test_trace_environment_is_restored_after_failure(self):
        old = os.environ.get(phases.TRACE_ENV)
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError,'injected'):
                with phases.trace_context(Path(temporary)):
                    self.assertEqual(os.environ[phases.TRACE_ENV],str(Path(temporary)/'phases.jsonl'))
                    raise RuntimeError('injected')
        self.assertEqual(os.environ.get(phases.TRACE_ENV),old)

    def test_nested_wrappers_count_as_one_leaf_and_not_extra_samples(self):
        rows=[{'startTimeUnixNano':str(a),'endTimeUnixNano':str(b)} for a,b in ((1,10),(2,9),(11,20),(11,20))]
        self.assertEqual(phases.leaf_calls(rows),[(2,9),(11,20)])

    def test_every_request_requires_sufficient_native_call_coverage(self):
        with TemporaryDirectory() as temporary:
            output=Path(temporary)
            write_json(output/'client-noise.json',{'samples':[{'id':'fixture','bucket':'shape-0',
                       'request':{'max_tokens':4},'started_wall_ns':100,'started_ns':0,'completed_ns':100}]})
            def trace(count):
                spans=[{'name':phases.CALL,'startTimeUnixNano':str(110+i*10),
                        'endTimeUnixNano':str(115+i*10)} for i in range(count)]
                spans.append({'name':'stage.scheduler_feature_iteration','startTimeUnixNano':'100','endTimeUnixNano':'200'})
                (output/'phases.jsonl').write_text(json.dumps({'resourceSpans':[{'scopeSpans':[{'spans':spans}]}]})+'\n')
            trace(3)
            self.assertEqual(phases.verify_trace(output)['requests'][0]['leaf_calls'],3)
            trace(2)
            with self.assertRaisesRegex(ValueError,'incomplete or ambiguous'):
                phases.verify_trace(output)


if __name__ == '__main__':
    unittest.main()
