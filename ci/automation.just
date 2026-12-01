# Offline automation and reporting recipes; no native build inputs.

inference-contracts:
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/inference_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/inference_markdown.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/inference_nightly.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/inference_performance_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/inference_performance_nightly.py

inference-publication-test:
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/inference_publication.py

automation-contracts: inference-contracts
    @"{{ automation_python }}" scripts/tests/ci_cuda_license.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/automation_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/upgrade_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/graph_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" scripts/tests/release_contracts.py

# The nightly comparison of main with the commit the last successful nightly measured.
inference-performance-nightly-plan:
    @"{{ automation_python }}" scripts/inference-performance-nightly.py plan

[positional-arguments]
inference-performance-nightly-report evidence:
    @"{{ automation_python }}" scripts/inference-performance-nightly.py report "$@"

[positional-arguments]
inference-performance-record evidence:
    @"{{ automation_python }}" scripts/inference-performance-record.py "$@"

inference-performance-nightly-verdict:
    @"{{ automation_python }}" scripts/inference-performance-nightly.py verdict

[positional-arguments]
inference-render-report format input *options:
    @"{{ automation_python }}" scripts/inference-render-report.py "$@"

ci-automation: automation-contracts inference-publication-test
    @bash scripts/ci-automation.sh

[positional-arguments]
ci-automation-setup directory:
    @bash scripts/ci-automation-setup.sh "$@"
