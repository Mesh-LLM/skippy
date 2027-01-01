#!/usr/bin/env python3
"""Generate a SLSA Provenance v1.0 predicate binding the verified release source commit.

actions/attest-build-provenance builds its default SLSA v1.0 predicate from the
GitHub Actions OIDC token's triggering SHA (claims.sha). When a release workflow
stages a version-bump candidate commit (Skippy's admission job), the built
binaries come from that candidate commit rather than the triggering commit.

This script builds a SLSA v1.0 predicate matching the GitHub Actions Workflow
buildType (`https://actions.github.io/buildtypes/workflow/v1`) and records the
verified candidate commit (`source_sha`) as the primary resolved dependency
(and retains the triggering commit when it differs).
"""

import argparse
import json
import os
import sys

GITHUB_BUILD_TYPE = "https://actions.github.io/buildtypes/workflow/v1"


def build_predicate(
    *,
    server_url: str,
    repository: str,
    repository_id: str,
    repository_owner_id: str,
    runner_environment: str,
    workflow_ref: str,
    ref: str,
    triggering_sha: str,
    source_sha: str,
    release_tag: str,
    event_name: str,
    run_id: str,
    run_attempt: str,
) -> dict:
    prefix = f"{repository}/"
    workflow_path = workflow_ref[len(prefix):] if workflow_ref.startswith(prefix) else workflow_ref
    workflow_path = workflow_path.split("@", 1)[0]

    resolved_dependencies = [
        {
            "uri": f"git+{server_url}/{repository}@{source_sha}",
            "digest": {"gitCommit": source_sha},
        }
    ]
    if triggering_sha and triggering_sha != source_sha:
        resolved_dependencies.append(
            {
                "uri": f"git+{server_url}/{repository}@{ref}",
                "digest": {"gitCommit": triggering_sha},
            }
        )

    return {
        "buildDefinition": {
            "buildType": GITHUB_BUILD_TYPE,
            "externalParameters": {
                "workflow": {
                    "ref": ref,
                    "repository": f"{server_url}/{repository}",
                    "path": workflow_path,
                },
                "release_tag": release_tag,
            },
            "internalParameters": {
                "github": {
                    "event_name": event_name,
                    "repository_id": repository_id,
                    "repository_owner_id": repository_owner_id,
                    "runner_environment": runner_environment,
                }
            },
            "resolvedDependencies": resolved_dependencies,
        },
        "runDetails": {
            "builder": {
                "id": f"{server_url}/{workflow_ref}",
            },
            "metadata": {
                "invocationId": f"{server_url}/{repository}/actions/runs/{run_id}/attempts/{run_attempt}",
            },
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha", required=True, help="Verified candidate commit SHA that built the artifacts")
    parser.add_argument("--release-tag", required=True, help="Intended release tag")
    parser.add_argument("--output", required=True, help="Path to write the SLSA v1.0 predicate JSON")
    args = parser.parse_args(argv)

    def required(name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            parser.error(f"{name} is required for GitHub build provenance")
        return value

    predicate = build_predicate(
        server_url=required("GITHUB_SERVER_URL").rstrip("/"),
        repository=required("GITHUB_REPOSITORY"),
        repository_id=required("GITHUB_REPOSITORY_ID"),
        repository_owner_id=required("GITHUB_REPOSITORY_OWNER_ID"),
        runner_environment=required("RUNNER_ENVIRONMENT"),
        workflow_ref=required("GITHUB_WORKFLOW_REF"),
        ref=required("GITHUB_REF"),
        triggering_sha=required("GITHUB_SHA"),
        source_sha=args.source_sha,
        release_tag=args.release_tag,
        event_name=required("GITHUB_EVENT_NAME"),
        run_id=required("GITHUB_RUN_ID"),
        run_attempt=required("GITHUB_RUN_ATTEMPT"),
    )

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(predicate, fh, indent=2)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
