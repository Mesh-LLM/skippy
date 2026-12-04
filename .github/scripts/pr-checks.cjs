// Protected-main controller. It reads candidate metadata but never executes it.
const expectedWorkflows = require('./pr-trigger-paths.cjs');
const forkRuns = require('./pr-fork-runs.cjs');
const validateAcceptance = require('./pr-acceptance.cjs');
const requireInferenceJobs = require('./pr-inference-checks.cjs');
const workflowPath = run => run.path?.split('@')[0];
const automaticPR = run => ['pull_request', 'pull_request_target'].includes(run.event);
const accepted = new Set(['success', 'skipped', 'neutral']);
const controllerName = 'Evaluate aggregate PR checks';

module.exports = async function aggregate({ github, context, core, depot = false }) {
  const repo = context.repo;
  const trigger = context.payload.workflow_run;
  const source = forkRuns.source(trigger) || context.payload.pull_request?.head.sha || trigger?.head_sha ||
    context.payload.check_run?.head_sha || context.payload.sha;
  if (!/^[a-f0-9]{40}$/i.test(source || '')) throw new Error('Invalid PR source SHA');
  let candidates = context.payload.pull_request ? [context.payload.pull_request] :
    trigger?.pull_requests || context.payload.check_run?.pull_requests;
  if (!candidates?.length) {
    candidates = await github.paginate(github.rest.pulls.list,
      { ...repo, state: 'open', per_page: 100 });
    candidates = candidates.filter(pr => pr.head.sha === source);
  }
  for (const candidate of candidates) {
    const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: candidate.number });
    if (pr.state !== 'open' || pr.head.sha !== source) {
      core.info('Ignoring a closed PR or superseded source');
      continue;
    }
    // An approved fork's native jobs run under main, so the PR page does not list them: link the status to that run.
    let forkRun;
    const status = (state, description) => github.rest.repos.createCommitStatus({
      ...repo, sha: source, context: 'PR checks', state, description,
      target_url: `https://github.com/${repo.owner}/${repo.repo}/actions/runs/${forkRun?.id || context.runId}`
    });
    try {
      await status('pending', 'Checking all applicable PR workflows');
      validateAcceptance(pr.body);
      const files = await github.paginate(github.rest.pulls.listFiles,
        { ...repo, pull_number: pr.number, per_page: 100 });
      if (files.length < pr.changed_files) {
        throw new Error('GitHub returned an incomplete PR file list');
      }
      const sameRepositoryPR = pr.head.repo?.id != null &&
        pr.head.repo.id === pr.base.repo?.id;
      const expected = expectedWorkflows(files, sameRepositoryPR, depot);
      const runs = await github.paginate(github.rest.actions.listWorkflowRunsForRepo,
        { ...repo, head_sha: source, per_page: 100 });
      if (!sameRepositoryPR && expected.has('.github/workflows/fork-native.yml')) {
        const forks = await github.paginate(github.rest.actions.listWorkflowRuns, {
          ...repo, workflow_id: 'fork-native.yml', event: 'workflow_run', per_page: 100,
          ...(pr.created_at ? { created: `>=${pr.created_at}` } : {}),
        });
        runs.push(...forks.filter(run => forkRuns.source(run) === source));
      }
      const latest = new Map();
      const supersededRunIds = new Set();
      for (const run of runs) {
        if ((forkRuns.source(run) || run.head_sha) !== source || (!automaticPR(run) && !forkRuns.source(run)) ||
            workflowPath(run) === '.github/workflows/pr-checks.yml' ||
            (run.pull_requests?.length && !run.pull_requests.some(p => p.number === pr.number))) continue;
        const key = `${run.workflow_id}:${run.event}`;
        supersededRunIds.add(String(run.id));
        if (!latest.has(key) || latest.get(key).id < run.id) latest.set(key, run);
      }
      let pending = false, awaitingApproval = false;
      for (const run of latest.values()) {
        supersededRunIds.delete(String(run.id));
        const path = workflowPath(run);
        const requiredFork = path === '.github/workflows/fork-native.yml' && expected.get(path) === run.event;
        const requiredInference = path === '.github/workflows/inference.yml' && expected.get(path) === run.event;
        if (expected.get(path) === run.event) expected.delete(path);
        if (requiredFork) forkRun = run;
        if (run.status !== 'completed') pending = true;
        // GitHub completes a fork run it is holding for maintainer approval; nothing has run or failed yet.
        else if (!sameRepositoryPR && run.event === 'pull_request' && run.conclusion === 'action_required') awaitingApproval = true;
        else if (!accepted.has(run.conclusion)) throw new Error(`${run.name}: ${run.conclusion || 'incomplete'}`);
        else if (requiredInference) await requireInferenceJobs(github, repo, run);
        else if (requiredFork) await forkRuns.requireForkJobs(github, repo, run, files);
      }
      // Include checks from other providers, and independent commit statuses.
      const checks = await github.paginate(github.rest.checks.listForRef,
        { ...repo, ref: source, filter: 'latest', per_page: 100 });
      const latestChecks = new Map();
      const repoPath = `${repo.owner}/${repo.repo}`.toLowerCase();
      for (const check of checks) {
        if (check.app?.slug === 'github-actions') {
          const job = check.details_url?.match(/^https:\/\/github\.com\/([^/]+\/[^/]+)\/actions\/runs\/(\d+)\/job\/\d+\/?$/i);
          if (job?.[1].toLowerCase() === repoPath && supersededRunIds.has(job[2])) continue;
        }
        const key = `${check.app?.id || check.app?.slug || ''}:${check.name}`;
        if (!latestChecks.has(key) || latestChecks.get(key).id < check.id) latestChecks.set(key, check);
      }
      for (const check of latestChecks.values()) {
        if (check.name === controllerName && check.app?.slug === 'github-actions') continue;
        if (check.status !== 'completed') pending = true;
        else if (!accepted.has(check.conclusion)) throw new Error(`${check.name}: ${check.conclusion || 'incomplete'}`);
      }
      const statuses = await github.paginate(github.rest.repos.listCommitStatusesForRef,
        { ...repo, ref: source, per_page: 100 });
      const seen = new Set(['PR checks']);
      for (const check of statuses) {
        if (seen.has(check.context)) continue;
        seen.add(check.context); // API returns newest status first for each context.
        if (check.state === 'pending') pending = true;
        else if (check.state !== 'success') throw new Error(`${check.context}: ${check.state}`);
      }
      // Re-read immediately before publishing: neither an old head nor body can green the PR.
      const { data: current } = await github.rest.pulls.get({ ...repo, pull_number: pr.number });
      if (current.state !== 'open' || current.head.sha !== source) continue;
      validateAcceptance(current.body);
      if (awaitingApproval) {
        await status('pending', 'Waiting for a maintainer to approve workflows');
      } else if (forkRun && forkRun.status !== 'completed') {
        const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRun,
          { ...repo, run_id: forkRun.id, filter: 'latest', per_page: 100 });
        const waiting = jobs.filter(job => job.status !== 'completed').map(job => job.name).join(', ');
        await status('pending', `Approved fork CI: waiting for ${waiting || 'jobs to start'}`.slice(0, 140));
      } else if (pending || expected.size) {
        await status('pending', 'Waiting for applicable PR checks to finish');
      } else {
        await status('success', 'All applicable PR checks passed or were intentionally skipped');
      }
    } catch (error) {
      await status('failure', String(error.message).slice(0, 140));
      core.setFailed(error.message);
    }
  }
};
