const { test } = require('node:test');
const assert = require('node:assert/strict');
const { mkdtempSync, mkdirSync, readFileSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { assess, describe, readOutcomes, retry, MAX_ATTEMPTS } = require('./inference-outcomes.cjs');

let nextId = 1;
const job = (name, conclusion, extra = {}) =>
  ({ id: nextId++, name, status: 'completed', conclusion, run_attempt: 1, ...extra });
const leg = (id, conclusion) => job(`qualification (${id})`, conclusion);
const outcomes = entries => new Map(entries.map(([configuration, outcome]) =>
  [configuration, { outcome, reason: `${outcome} fixture` }]));

test('a lab outage is retryable and never a pass', () => {
  const result = assess([job('plan', 'success'), leg('a-standalone', 'success'), leg('b-split', 'failure'),
    job('summary', 'failure')], outcomes([['b-split', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'infrastructure');
  assert.equal(result.retryable, true);
  assert.match(describe(result), /Lab unavailable for 1 leg\(s\); retrying \(attempt 2 of 3\)/);
});

test('one candidate failure makes the run a regression and stops retries', () => {
  const result = assess([leg('a-standalone', 'failure'), leg('b-split', 'failure')],
    outcomes([['a-standalone', 'failed'], ['b-split', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'failed');
  assert.equal(result.retryable, false);
  assert.equal(describe(result), 'Inference failed: a-standalone');
});

test('a leg killed before it recorded an outcome was not judged', () => {
  const result = assess([leg('a-standalone', 'cancelled'), leg('b-split', 'timed_out')], new Map(), 1);
  assert.deepEqual(result.unjudged.map(item => item.id), ['a-standalone', 'b-split']);
  assert.equal(result.retryable, true);
});

test('retries stop after the attempt budget', () => {
  const result = assess([leg('a-standalone', 'failure')], outcomes([['a-standalone', 'infrastructure']]),
    MAX_ATTEMPTS);
  assert.equal(result.retryable, false);
  assert.match(describe(result), /after 3 attempts; candidate unjudged/);
});

test('admission failures are not retried as lab outages', () => {
  const result = assess([job('plan', 'failure'), leg('a-standalone', 'failure')],
    outcomes([['a-standalone', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'blocked');
  assert.equal(result.retryable, false);
});

test('the latest execution of a re-run leg governs', () => {
  const first = leg('a-standalone', 'failure');
  const rerun = { ...leg('a-standalone', 'success'), run_attempt: 2 };
  const result = assess([first, rerun], outcomes([['a-standalone', 'infrastructure']]), 2);
  assert.equal(result.verdict, 'passed');
});

test('fork controller prefixes are recognised', () => {
  const result = assess([job('inference / qualification (a-split)', 'failure'), job('inference / summary', 'failure')],
    outcomes([['a-split', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'infrastructure');
});

test('outcome files are read as data with known values only', () => {
  const root = mkdtempSync(join(tmpdir(), 'outcomes-'));
  const write = (name, value) => {
    mkdirSync(join(root, name));
    writeFileSync(join(root, name, 'outcome.json'), typeof value === 'string' ? value : JSON.stringify(value));
  };
  write('inference-a-1-1', { configuration: 'a', outcome: 'infrastructure', reason: 'x'.repeat(1000) });
  write('inference-b-1-1', { configuration: 'b', outcome: 'passed-anyway' });
  write('inference-c-1-1', '{not json');
  const read = readOutcomes(root);
  assert.deepEqual([...read.keys()], ['a']);
  assert.equal(read.get('a').reason.length, 300);
  assert.equal(readOutcomes(join(root, 'missing')).size, 0);
});

function harness({ jobs, current = {}, runs = [], pulls = [], release = false, fork = null, event = 'pull_request_target', main = 'f'.repeat(40) }) {
  const jobsOf = id => runs.find(other => other.id === id)?.jobs ?? jobs;
  const calls = [];
  const summary = { addHeading() { return this; }, addRaw() { return this; }, async write() {} };
  const github = {
    paginate: async (route, options) => (await route(options)).data,
    rest: { actions: {
      listJobsForWorkflowRun: async ({ run_id }) => ({ data: jobsOf(run_id) }),
      getWorkflowRun: async () => ({ data: { status: 'completed', run_attempt: 1, ...current } }),
      listWorkflowRuns: async ({ head_sha, event: filterEvent, branch } = {}) => {
        const matched = runs.filter(other =>
          (!head_sha || (other.head_sha ?? run.head_sha) === head_sha) &&
          (!filterEvent || other.event === filterEvent) &&
          (!branch || (other.head_branch ?? 'main') === branch));
        return { data: fork ? matched : { workflow_runs: matched } };
      },
      reRunWorkflowFailedJobs: async value => calls.push(value),
    }, repos: { listPullRequestsAssociatedWithCommit: async () => ({ data: pulls }) },
    pulls: { get: async ({ pull_number }) => ({ data: pulls.find(pull => pull.number === pull_number) }) },
    git: { getRef: async () => ({ data: { object: { sha: main } } }) } },
  };
  const run = { id: 10, workflow_id: 7, head_sha: 'f'.repeat(40), event, run_attempt: 1 };
  if (release) Object.assign(run, { name: 'Release', head_branch: 'main', event: 'schedule' });
  if (fork) {
    Object.assign(run, { name: fork, display_title: fork, path: '.github/workflows/fork-native.yml',
      event: 'workflow_run', created_at: '2026-12-23T03:15:35Z' });
    // GitHub does not associate a fork's commit with its open PR.
    github.rest.repos.listPullRequestsAssociatedWithCommit = async () => ({ data: [] });
  }
  const context = { repo: { owner: 'o', repo: 'r' }, payload: { workflow_run: run } };
  const core = { summary, info() {}, setOutput() {} };
  return { calls, args: { github, context, core, directory: null, sleep: async () => {} } };
}

const outage = [leg('a-standalone', 'failure'), job('summary', 'failure')];

test('the controller re-runs failed jobs of a current PR head', async () => {
  const { calls, args } = harness({ jobs: outage,
    pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }] });
  const result = await retry(args);
  assert.equal(result.retried, true);
  assert.deepEqual(calls, [{ owner: 'o', repo: 'r', run_id: 10 }]);
});

test('the controller re-runs an unjudged release leg on current main', async () => {
  const jobs = [job('admission', 'success'), job('validation / Full CI gate', 'success'),
    job('inference / qualification (a-split)', 'failure'), job('inference / summary', 'failure'),
    job('verify', 'skipped'), job('publish', 'skipped')];
  const { calls, args } = harness({ jobs, release: true });
  assert.equal((await retry(args)).retried, true);
  assert.deepEqual(calls, [{ owner: 'o', repo: 'r', run_id: 10 }]);

  for (const options of [
    { main: '0'.repeat(40) },
    { runs: [{ id: 11, event: 'workflow_dispatch' }] },
    { jobs: [...jobs, job('validation / Windows GPU smoke', 'failure')] },
    { jobs: [...jobs, job('publish', 'failure')] },
  ]) {
    const { calls, args } = harness({ jobs, release: true, ...options });
    await retry(args);
    assert.deepEqual(calls, []);
  }
});

const forkSha = 'a'.repeat(40);
const forkPull = (number, sha = forkSha, state = 'open') => ({ number, state, head: { sha } });
const admission = (number, conclusion = 'success') => job('admission', conclusion, { steps: [
  { name: 'Run actions/checkout', status: 'completed', conclusion: 'success' },
  { name: `Admitted fork PR ${number}`, status: 'completed', conclusion: conclusion === 'success' ? 'success' : 'skipped' }] });
const forkOutage = number => [admission(number), job('ci / Clippy', 'success'),
  job('inference / qualification (a-split)', 'failure'), job('inference / summary', 'failure')];
const laterRun = (jobs, extra = {}) => ({ id: 11, event: 'workflow_run', status: 'completed', run_attempt: 1,
  path: '.github/workflows/fork-native.yml', display_title: forkSha, jobs, ...extra });
const retryFork = async options => {
  const { calls, args } = harness({ jobs: forkOutage(12), fork: forkSha, pulls: [forkPull(12)], ...options });
  await retry(args);
  return calls;
};

test('the controller re-runs an unjudged leg of an approved fork commit', async () => {
  // A later run for another fork has the same head_sha, main.
  const other = laterRun(forkOutage(13), { display_title: 'b'.repeat(40) });
  assert.deepEqual(await retryFork({ runs: [other] }), [{ owner: 'o', repo: 'r', run_id: 10 }]);

  for (const options of [
    { pulls: [forkPull(12, '0'.repeat(40))] },
    { pulls: [forkPull(12, forkSha, 'closed')] },
    { fork: 'Ignored fork CI trigger' },
    { jobs: [...forkOutage(12), job('ci / Quality canary', 'failure')] },
    { jobs: forkOutage(12).slice(1) },
  ]) assert.deepEqual(await retryFork(options), []);
});

test('a fork retry follows the admitted PR when another PR has the same commit', async () => {
  assert.deepEqual(await retryFork({ pulls: [forkPull(12, forkSha, 'closed'), forkPull(13)] }), []);
  assert.equal((await retryFork({ pulls: [forkPull(12), forkPull(13)], runs: [laterRun(forkOutage(13))] })).length, 1);
});

test('only an admitted run for the same PR replaces a fork run', async () => {
  for (const jobs of [[admission(12, 'failure')], [admission(12, 'cancelled')], []]) {
    assert.equal((await retryFork({ runs: [laterRun(jobs)] })).length, 1);
  }
  assert.deepEqual(await retryFork({ runs: [laterRun(forkOutage(12))] }), []);
  // Re-running this one now would cancel a replacement that is still being admitted.
  const admitting = job('admission', null, { status: 'in_progress', steps: [] });
  for (const jobs of [[admitting], []]) {
    assert.deepEqual(await retryFork({ runs: [laterRun(jobs, { status: 'in_progress' })] }), []);
  }
});

test('the controller leaves superseded and already re-run runs alone', async () => {
  for (const options of [
    { pulls: [{ state: 'open', head: { sha: '0'.repeat(40) } }] },
    { pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }], runs: [{ id: 11, event: 'pull_request_target' }] },
    { pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }], current: { run_attempt: 2 } },
  ]) {
    const { calls, args } = harness({ jobs: outage, ...options });
    await retry(args);
    assert.equal(calls.length, 0);
  }
});

test('the controller never re-runs a regression', async () => {
  const root = mkdtempSync(join(tmpdir(), 'outcomes-'));
  mkdirSync(join(root, 'inference-a'));
  writeFileSync(join(root, 'inference-a', 'outcome.json'),
    JSON.stringify({ configuration: 'a-standalone', outcome: 'failed' }));
  const { calls, args } = harness({ jobs: outage, pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }] });
  const result = await retry({ ...args, directory: root });
  assert.equal(result.verdict, 'failed');
  assert.equal(calls.length, 0);
});

test('inference-retry workflow includes main push baseline runs and retry handles push events', async () => {
  const retryWorkflow = readFileSync(join(__dirname, '../workflows/inference-retry.yml'), 'utf8');
  assert.match(retryWorkflow, /contains\(fromJSON\('\["pull_request_target","schedule","workflow_dispatch","push"\]'\)/);
  const { calls, args } = harness({ jobs: outage, event: 'push',
    runs: [
      { id: 11, event: 'workflow_dispatch', head_sha: '0'.repeat(40), head_branch: 'main' },
      { id: 12, event: 'push', head_sha: '0'.repeat(40), head_branch: 'other' },
    ] });
  assert.equal((await retry(args)).retried, true);
  assert.deepEqual(calls, [{ owner: 'o', repo: 'r', run_id: 10 }]);
  for (const newer of [
    { id: 11, event: 'push', head_sha: 'f'.repeat(40), head_branch: 'main' },
    { id: 11, event: 'push', head_sha: '0'.repeat(40), head_branch: 'main' },
  ]) {
    const supersededPush = harness({ jobs: outage, event: 'push', runs: [newer] });
    await retry(supersededPush.args);
    assert.deepEqual(supersededPush.calls, []);
  }
});
