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

SLSA_PREDICATE_V1_TYPE = "https://slsa.dev/provenance/v1"
GITHUB_BUILD_TYPE = "https://actions.github.io/buildtypes/workflow/v1"


def build_predicate(
    *,
    server_url: str,
    repository: str,
    workflow_ref: str,
    ref: str,
    triggering_sha: str,
    source_sha: str,
    release_tag: str,
    event_name: str,
    repository_id: str,
    repository_owner_id: str,
    runner_environment: str,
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

    predicate = build_predicate(
        server_url=os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/"),
        repository=os.environ["GITHUB_REPOSITORY"],
        workflow_ref=os.environ["GITHUB_WORKFLOW_REF"],
        ref=os.environ["GITHUB_REF"],
        triggering_sha=os.environ.get("GITHUB_SHA", ""),
        source_sha=args.source_sha,
        release_tag=args.release_tag,
        event_name=os.environ["GITHUB_EVENT_NAME"],
        repository_id=os.environ["GITHUB_REPOSITORY_ID"],
        repository_owner_id=os.environ["GITHUB_REPOSITORY_OWNER_ID"],
        runner_environment=os.environ["RUNNER_ENVIRONMENT"],
        run_id=os.environ.get("GITHUB_RUN_ID", "0"),
        run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
    )

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(predicate, fh, indent=2)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
