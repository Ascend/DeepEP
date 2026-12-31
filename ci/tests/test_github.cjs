// Copyright (c) 2026, Lu Lu
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const {
  request, validateReport, expectedStages, markPending, dispatchFromComment, prepare, finalize,
  prepareDaily, nextNightlyBuild, nightlyRetry, nightlyRunnerLocation, finalizeDaily,
  prepareRelease, nextReleaseBuild, finalizeRelease,
} = require('../github.cjs');

const env = {
  CI_PR: '8', CI_MODE: 'default', CI_HEAD_SHA: 'a'.repeat(40), CI_BASE_SHA: 'b'.repeat(40),
  CI_TRUSTED_SHA: 'b'.repeat(40), CI_BASE_REF: 'main', GITHUB_RUN_ID: '100', GITHUB_RUN_ATTEMPT: '2',
  CI_A5_RESULT: 'success', CI_DOWNLOAD_RESULT: 'success',
};
const defaultContexts = [
  'DeepEP / NPU / Environment and Package',
  'DeepEP / Mesh PCIe / Dispatch', 'DeepEP / Mesh PCIe / Combine',
  'DeepEP / Global Clos / Dispatch', 'DeepEP / Global Clos / Combine',
  'DeepEP / MegaMoE', 'DeepEP / A5 HT',
];
const autoContexts = [
  'DeepEP / Auto / Environment and Package',
  'DeepEP / Auto / Dispatch', 'DeepEP / Auto / Combine', 'DeepEP / Auto HT',
];

function report(mode = 'default', world = 2) {
  return {
    schema: 1, status: 'success', pr: '8', mode, world,
    head_sha: env.CI_HEAD_SHA, base_sha: env.CI_BASE_SHA, trusted_sha: env.CI_TRUSTED_SHA,
    run_id: '100', run_attempt: '2', wheel_sha256: crypto.createHash('sha256').update('test wheel').digest('hex'), source_sha256: 'e'.repeat(64),
    stages: expectedStages(world, mode).map(name => ({ name, status: 'success' })),
  };
}

test('reject malformed dispatch parameters', () => {
  for (const CI_PR of [undefined, '', ' ', '-1', '1;echo', '1.0', '9007199254740992']) {
    assert.throws(() => request({ ...env, CI_PR }));
  }
  for (const CI_MODE of [undefined, '', 'quick', 'full', 'direct', 'scoped']) {
    assert.throws(() => request({ ...env, CI_MODE }), /Invalid CI mode/);
    assert.throws(() => expectedStages(4, CI_MODE), /Unknown NPU suite/);
  }
});

test('default suite checks two MTE shapes and six UDMA shapes plus MegaMoE', () => {
  assert.deepEqual(expectedStages(2, 'default'), [
    'environment', 'package',
    'mesh_pcie-dispatch-t32', 'mesh_pcie-combine-t32', 'mesh_pcie-dispatch-t257', 'mesh_pcie-combine-t257',
    'global_clos-dispatch-t8192-h2816', 'global_clos-combine-t8192-h2816',
    'global_clos-dispatch-t8192-h6144', 'global_clos-combine-t8192-h6144',
    'global_clos-dispatch-t8192-h7168', 'global_clos-combine-t8192-h7168',
    'global_clos-dispatch-t16384-h2816', 'global_clos-combine-t16384-h2816',
    'global_clos-dispatch-t16384-h6144', 'global_clos-combine-t16384-h6144',
    'global_clos-dispatch-t16384-h7168', 'global_clos-combine-t16384-h7168',
    'megamoe',
  ]);
});

test('reject stale, partial and diagnostic-only reports', () => {
  validateReport(report(), env);
  for (const mutation of [
    { head_sha: 'old' }, { run_attempt: '1' }, { mode: 'full' }, { status: 'failure' },
    { stages: [] }, { wheel_sha256: '' }, { world: 3 }, { schema: 2 },
  ]) assert.throws(() => validateReport({ ...report(), ...mutation }, env));
  const failed = report();
  failed.stages[1].status = 'skipped';
  assert.throws(() => validateReport(failed, env));
});

function mocks() {
  const dispatches = [];
  const statuses = [];
  const comments = [];
  const warnings = [];
  const failures = [];
  const outputs = {};
  const pr = {
    state: 'open', draft: false, mergeable: true, html_url: 'https://github.com/owner/DeepEP/pull/8',
    user: { login: 'pr-author' },
    head: { sha: env.CI_HEAD_SHA, repo: { full_name: 'fork/DeepEP' } }, base: { ref: 'main' },
  };
  const github = { rest: {
    actions: { createWorkflowDispatch: async input => dispatches.push(input) },
    issues: { createComment: async input => comments.push(input) },
    pulls: { get: async () => ({ data: pr }) },
    repos: {
      getCollaboratorPermissionLevel: async () => ({ data: { permission: 'admin' } }),
      get: async () => ({ data: { default_branch: 'main' } }),
      getBranch: async () => ({ data: { commit: { sha: env.CI_BASE_SHA } } }),
      getCombinedStatusForRef: async () => ({ data: { statuses: [] } }),
      createCommitStatus: async s => statuses.push(s),
    },
  } };
  const core = {
    warning: message => warnings.push(message),
    setFailed: message => failures.push(message), setOutput: (k, v) => { outputs[k] = v; },
    summary: { addHeading() { return this; }, addRaw() { return this; }, addTable() { return this; }, async write() {} },
  };
  const context = {
    actor: 'admin', ref: 'refs/heads/main', sha: env.CI_TRUSTED_SHA, repo: { owner: 'owner', repo: 'DeepEP' },
    serverUrl: 'https://github.com', runId: 100, issue: { number: 8 },
    payload: { pull_request: pr, comment: { body: '' } },
  };
  return { github, core, context, pr, dispatches, statuses, comments, warnings, failures, outputs, env };
}

function pendingRun() {
  const m = mocks();
  m.pr.head.repo.id = 42;
  m.context.payload = {
    repository: { default_branch: 'main' },
    workflow_run: {
      head_repository: { id: 42, owner: { login: 'fork' } },
      head_branch: 'ci/topic', head_sha: env.CI_HEAD_SHA, pull_requests: [],
    },
  };
  m.github.rest.pulls.list = async input => {
    assert.deepEqual(input, { ...m.context.repo, state: 'open', base: 'main', head: 'fork:ci/topic' });
    return { data: [m.pr] };
  };
  return m;
}

test('initialize only missing default contexts on a fork PR without a run-to-PR link', async () => {
  const m = pendingRun();
  await markPending(m);
  assert.deepEqual(m.statuses.map(s => s.context), [defaultContexts.at(-1), ...defaultContexts.slice(0, -1)]);
  assert.ok(m.statuses.every(s => s.sha === env.CI_HEAD_SHA && s.target_url === m.pr.html_url && s.state === 'pending'));
  assert.equal(m.dispatches.length, 0);
  m.statuses.length = 0;
  m.github.rest.repos.getCombinedStatusForRef = async () => ({
    data: { statuses: [{ context: 'DeepEP / A5 HT', state: 'success' }] },
  });
  await markPending(m);
  assert.deepEqual(m.statuses.map(s => s.context), defaultContexts.slice(0, -1));
  assert.ok(m.statuses.every(status => status.sha === env.CI_HEAD_SHA && status.state === 'pending'));
});

test('skip stale runs, drafts, missing forks and PRs no longer open against the default branch', async () => {
  for (const change of [
    m => { m.pr.head.sha = 'f'.repeat(40); },
    m => { m.pr.draft = true; },
    m => { m.pr.head.repo.id = 43; },
    m => { m.pr.head.repo = null; },
    m => { m.context.payload.workflow_run.head_repository = null; },
    m => { m.context.payload.workflow_run.head_branch = null; },
    m => { m.github.rest.pulls.list = async () => ({ data: [] }); },
  ]) {
    const m = pendingRun();
    change(m);
    m.github.rest.repos.getCombinedStatusForRef = async () => assert.fail('unexpected status lookup');
    await markPending(m);
    assert.equal(m.statuses.length, 0);
  }
});

test('a delayed pending request preserves all statuses from an existing NPU run', async () => {
  const m = pendingRun();
  m.github.rest.repos.getCombinedStatusForRef = async ({ ref }) => {
    assert.equal(ref, env.CI_HEAD_SHA);
    return { data: { statuses: defaultContexts.map(context => ({ context, state: 'pending' })) } };
  };
  await markPending(m);
  assert.equal(m.statuses.length, 0);
});

test('write collaborators can request the default suite or optional Auto suite', async () => {
  for (const role_name of ['write', 'maintain']) {
    for (const [command, mode] of [
      ['/run-npu-ci', 'default'], ['/run-npu-ci auto', 'auto'],
    ]) {
      const m = mocks();
      m.context.actor = 'contributor';
      m.context.payload.comment.body = command;
      m.github.rest.repos.getCollaboratorPermissionLevel = async ({ username }) => {
        assert.equal(username, 'contributor');
        return { data: { permission: 'write', role_name } };
      };
      await dispatchFromComment(m);
      assert.deepEqual(m.dispatches, [{
        ...m.context.repo, workflow_id: 'npu-ci.yml', ref: 'main',
        inputs: { pr_number: '8', ci_mode: mode, requested_by: 'contributor' },
      }]);

      m.context.actor = 'github-actions[bot]';
      m.env = { ...env, CI_MODE: mode, CI_TRIGGERING_ACTOR: m.context.actor, CI_REQUESTED_BY: 'contributor' };
      await prepare(m);
      assert.equal(m.outputs.head_sha, env.CI_HEAD_SHA);
      const contexts = mode === 'auto' ? autoContexts : defaultContexts;
      assert.deepEqual(m.statuses.map(s => s.context), [contexts.at(-1), ...contexts.slice(0, -1)]);
      assert.ok(m.statuses.every(s => s.state === 'pending' && s.sha === env.CI_HEAD_SHA));
    }
  }
});

test('the PR author can run either NPU suite without write access', async () => {
  for (const [command, mode] of [['/run-npu-ci', 'default'], ['/run-npu-ci auto', 'auto']]) {
    const m = mocks();
    m.context.actor = 'PR-Author';
    m.context.payload.comment.body = command;
    m.github.rest.repos.getCollaboratorPermissionLevel = async () => assert.fail('unexpected collaborator lookup');
    await dispatchFromComment(m);
    assert.deepEqual(m.dispatches[0].inputs, {
      pr_number: '8', ci_mode: mode, requested_by: 'PR-Author',
    });

    m.context.actor = 'github-actions[bot]';
    m.env = { ...env, CI_MODE: mode, CI_TRIGGERING_ACTOR: m.context.actor, CI_REQUESTED_BY: 'PR-Author' };
    await prepare(m);
    assert.equal(m.outputs.head_sha, env.CI_HEAD_SHA);

    m.env.CI_REQUESTED_BY = 'other-user';
    m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'none' } });
    await assert.rejects(prepare(m), /write access/);
  }
});

test('comment dispatch requires a valid command, an authorized requester and a ready PR', async () => {
  const m = mocks();
  for (const suffix of ['quick', 'full', 'direct', 'default', 'unsupported', 'auto extra']) {
    m.context.payload.comment.body = `/run-npu-ci ${suffix}`;
    await dispatchFromComment(m);
    assert.equal(m.dispatches.length, 0, m.context.payload.comment.body);
  }

  for (const command of ['/run-npu-ci', '/run-npu-ci auto']) {
    m.context.payload.comment.body = command;
    for (const permission of ['read', 'none']) {
      m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission } });
      await assert.rejects(dispatchFromComment(m), /write access/);
    }
  }
  m.context.actor = 'pr-author';
  m.pr.draft = true;
  await assert.rejects(dispatchFromComment(m), /ready PR/);
  assert.equal(m.dispatches.length, 0);
});

test('both NPU suites accept a behind PR and reject conflicts before dispatch or device checks', async () => {
  for (const [command, mode] of [['/run-npu-ci', 'default'], ['/run-npu-ci auto', 'auto']]) {
    const m = mocks();
    m.context.actor = 'pr-author';
    m.context.payload.comment.body = command;
    m.env = { ...env, CI_MODE: mode, CI_TRIGGERING_ACTOR: 'github-actions[bot]', CI_REQUESTED_BY: 'pr-author' };
    m.pr.mergeable_state = 'behind';
    await dispatchFromComment(m);
    await prepare(m);
    assert.equal(m.dispatches.length, 1);
    assert.equal(m.outputs.head_sha, env.CI_HEAD_SHA);

    m.pr.mergeable = false;
    m.pr.mergeable_state = 'dirty';
    m.statuses.length = 0;
    await assert.rejects(dispatchFromComment(m), /merge conflicts/);
    await assert.rejects(prepare(m), /merge conflicts/);
    assert.equal(m.dispatches.length, 1);
    assert.deepEqual(m.statuses, []);
  }
});

test('comment dispatch waits for GitHub to compute mergeability', async () => {
  const m = mocks();
  m.context.payload.comment.body = '/run-npu-ci';
  let reads = 0;
  m.github.rest.pulls.get = async () => ({ data: { ...m.pr, mergeable: ++reads === 1 ? null : true } });
  await dispatchFromComment(m);
  assert.equal(reads, 2);
  assert.equal(m.dispatches.length, 1);
});

test('prepare checks the current authorizer and default branch definition', async () => {
  const invalid = mocks();
  invalid.env = { ...env, CI_MODE: 'full' };
  await assert.rejects(prepare(invalid), /Invalid CI mode/);
  await assert.rejects(finalize(invalid), /Invalid CI mode/);
  assert.deepEqual(invalid.statuses, []);
  const m = mocks();
  await prepare(m);
  assert.equal(m.outputs.head_sha, env.CI_HEAD_SHA);
  assert.equal(m.outputs.base_ref, 'main');
  assert.equal(m.statuses.length, defaultContexts.length);
  assert.equal(m.statuses[0].state, 'pending');
  const writer = mocks();
  writer.context.actor = 'contributor';
  writer.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'write' } });
  await assert.rejects(prepare(writer), /admin access/);
  assert.equal(writer.statuses.length, 0);
  const branch = mocks();
  branch.context.ref = 'refs/heads/pr-changes';
  await assert.rejects(prepare(branch), /default branch/);
  const stale = mocks();
  stale.env = { ...env, CI_TRUSTED_SHA: 'c'.repeat(40) };
  await assert.rejects(prepare(stale), /Default branch changed/);
  const rerun = mocks();
  rerun.env = { ...env, CI_TRIGGERING_ACTOR: 'contributor', CI_REQUESTED_BY: 'admin' };
  rerun.github.rest.repos.getCollaboratorPermissionLevel = async ({ username }) => ({
    data: { permission: username === 'admin' ? 'admin' : 'write' },
  });
  await assert.rejects(prepare(rerun), /admin access/);
  const revoked = mocks();
  revoked.env = { ...env, CI_MODE: 'auto', CI_TRIGGERING_ACTOR: 'github-actions[bot]', CI_REQUESTED_BY: 'contributor' };
  revoked.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'read' } });
  await assert.rejects(prepare(revoked), /write access/);
  assert.deepEqual(revoked.statuses, []);
});

test('Nightly requires dispatch and checks the triggering actor on both runs and reruns', async () => {
  const m = mocks();
  m.context.eventName = 'schedule';
  m.env = { ...env, CI_PR: '', GITHUB_RUN_ATTEMPT: '1', CI_TRIGGERING_ACTOR: 'requester' };
  await assert.rejects(prepareDaily(m), /workflow_dispatch/);
  m.context.eventName = 'workflow_dispatch';
  m.github.rest.repos.getCollaboratorPermissionLevel = async ({ username }) => {
    assert.equal(username, 'requester');
    return { data: { permission: 'read' } };
  };
  for (const attempt of ['1', '2']) {
    m.env.GITHUB_RUN_ATTEMPT = attempt;
    await assert.rejects(prepareDaily(m), /write access/);
  }
});

test('Nightly reads only the upload runner cloud and region from the public provisioner group', t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-runner-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const node = path.join(root, 'externals', 'node24', 'bin', 'node');
  const file = path.join(root, '.setup_info');
  const group = 'Runner Image Provisioner';
  const hidden = { group: '_internal_', detail: 'Cloud: Other\nRegion: private' };
  fs.writeFileSync(file, JSON.stringify([hidden, { group, detail: 'Worker ID: 123\nRegion: us-west-2\nCloud: AWS' }]));
  assert.equal(nightlyRunnerLocation(node), 'AWS/us-west-2');
  fs.writeFileSync(file, JSON.stringify([{ Group: group, Detail: 'Region: eastus\r\nCloud: Azure\r\n' }]));
  assert.equal(nightlyRunnerLocation(node), 'Azure/eastus');
  for (const detail of ['Cloud: AWS', 'Region: eastus', 'Cloud: AWS\nRegion: invalid::value']) {
    fs.writeFileSync(file, JSON.stringify([hidden, { group, detail }]));
    assert.equal(nightlyRunnerLocation(node), 'unknown');
  }
  fs.writeFileSync(file, 'invalid json');
  assert.equal(nightlyRunnerLocation(node), 'unknown');
  fs.unlinkSync(file);
  assert.equal(nightlyRunnerLocation(node), 'unknown');
});

test('Daily runs the default suite on the exact default branch revision', async () => {
  const m = mocks();
  m.context.eventName = 'workflow_dispatch';
  m.github.rest.pulls.get = async () => assert.fail('Looked up a PR');
  m.github.rest.repos.getBranch = async () => assert.fail('Looked up a moving branch tip');
  m.env = { ...env, CI_PR: '' };
  await prepareDaily(m);
  assert.deepEqual(m.statuses, []);
  const auto = { ...m, env: { ...m.env, CI_MODE: 'auto' } };
  await assert.rejects(prepareDaily(auto), /only the default suite/);
  await assert.rejects(finalizeDaily(auto), /only the default suite/);
  await assert.rejects(prepareDaily({ ...m, context: { ...m.context, ref: 'refs/heads/topic' } }), /default branch/);
  await assert.rejects(prepareDaily({ ...m, context: { ...m.context, sha: env.CI_HEAD_SHA } }), /workflow revision/);
  for (const role_name of ['write', 'maintain']) {
    m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'write', role_name } });
    await prepareDaily(m);
  }
  for (const permission of ['read', 'triage', 'none']) {
    m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission } });
    await assert.rejects(prepareDaily(m), /write access/);
  }
});

function releaseRequest(branch = 'release/1.0') {
  const m = mocks();
  m.context.eventName = 'workflow_dispatch';
  m.context.payload.inputs = { branch };
  m.env = { ...env, CI_PR: '', CI_TRIGGERING_ACTOR: 'maintainer' };
  return m;
}

test('release resolves the exact branch in the current repo under the default workflow', async () => {
  const m = releaseRequest();
  m.github.rest.repos.getCollaboratorPermissionLevel = async ({ username }) => {
    assert.equal(username, 'maintainer');
    return { data: { permission: 'write' } };
  };
  m.github.rest.repos.getBranch = async params => {
    assert.deepEqual(params, { ...m.context.repo, branch: 'release/1.0' });
    return { data: { name: params.branch, commit: { sha: env.CI_HEAD_SHA } } };
  };
  assert.equal(await prepareRelease(m), env.CI_HEAD_SHA);
  assert.deepEqual(m.statuses, []);
  await assert.rejects(prepareRelease({ ...m, context: { ...m.context, eventName: 'schedule' } }), /manual/);
  await assert.rejects(prepareRelease({ ...m, context: { ...m.context, ref: 'refs/heads/topic' } }), /default branch/);
  await assert.rejects(prepareRelease({ ...m, context: { ...m.context, sha: env.CI_HEAD_SHA } }), /workflow revision/);
  m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'read' } });
  await assert.rejects(prepareRelease(m), /write access/);
});

test('release never falls back to main for missing, redirected or malformed branches', async () => {
  for (const branch of ['', ' ', ' release/1.0', 'refs/heads/topic', 'refs/tags/v1']) {
    await assert.rejects(prepareRelease(releaseRequest(branch)), /branch name/);
  }
  const m = releaseRequest();
  m.github.rest.repos.getBranch = async () => { throw new Error('branch not found'); };
  await assert.rejects(prepareRelease(m), /branch not found/);
  for (const [name, sha] of [['main', env.CI_HEAD_SHA], ['release/1.0', '1234']]) {
    m.github.rest.repos.getBranch = async () => ({ data: { name, commit: { sha } } });
    await assert.rejects(prepareRelease(m), /exact target branch/);
  }
});

function wheelBuild(next, time, ...pages) {
  const context = { repo: { owner: 'Ascend', repo: 'DeepEP' }, payload: { repository: { id: 42, default_branch: 'main' } } };
  const actions = { listArtifactsForRepo: async () => {} };
  const paginate = {
    async *iterator(method, params) {
      assert.equal(method, actions.listArtifactsForRepo);
      assert.deepEqual(params, { ...context.repo, per_page: 100 });
      for (const data of pages) {
        if (data instanceof Error) throw data;
        yield { data };
      }
    },
  };
  return next({ github: { rest: { actions }, paginate }, context, now: new Date(time) });
}

const nightlyBuild = (time, ...pages) => wheelBuild(nextNightlyBuild, time, ...pages);

function diagnostic(id, attempt, stamp, overrides) {
  return {
    name: `deepep-${id}-${attempt}-default-${stamp}`,
    workflow_run: { id, head_repository_id: 42, head_branch: 'main', ...overrides },
  };
}

test('Nightly counts builds and reruns together and resets at Beijing midnight', async () => {
  const first = diagnostic(123, 1, '20261224-1');
  const retry = diagnostic(123, 2, '20261224-2');
  const time = '2026-12-24T15:59:59Z';
  assert.equal(await nightlyBuild(time, []), '20261224-1');
  assert.equal(await nightlyBuild(time, [first]), '20261224-2');
  assert.equal(await nightlyBuild(time, [retry, first]), '20261224-3');
  assert.equal(await nightlyBuild('2026-12-24T16:00:00Z', [retry, first]), '20261225-1');
});

test('release builds share a daily sequence independent of Nightly', async () => {
  const time = '2026-12-24T15:59:59Z';
  const nightly = diagnostic(100, 1, '20261224-1');
  const release = { ...diagnostic(101, 1), name: 'deepep-101-1-release-20261224-3' };
  assert.equal(await wheelBuild(nextReleaseBuild, time, [nightly]), '20261224-1');
  assert.equal(await wheelBuild(nextReleaseBuild, time, [nightly], [release]), '20261224-4');
  assert.equal(await nightlyBuild(time, [nightly, release]), '20261224-2');
  assert.equal(await wheelBuild(nextReleaseBuild, '2026-12-24T16:00:00Z', [release]), '20261225-1');
});

test('Nightly uses the highest same-day build across pages, ignoring unrelated artifacts', async () => {
  const other = [
    diagnostic(1, 1, '20261224-13', { head_repository_id: 99 }),
    diagnostic(2, 1, '20261224-14', { head_branch: 'topic' }),
    diagnostic(3, 1, '20261224-15', { id: 4 }),
    diagnostic(5, 1, '20261224-16-dev'),
    diagnostic(6, 1, '20261223-17'),
    { name: 'deepep-7-1-default-20261224-18' },
    { ...diagnostic(8, 1, 'unused'), name: 'deepep-8-1-default' },
    diagnostic(11, 1, 'no-wheel'),
  ];
  const time = '2026-12-24T10:00:00Z';
  const builds = [diagnostic(9, 1, '20261224-12'), diagnostic(10, 1, '20261224-9')];
  assert.equal(await nightlyBuild(time, other), '20261224-1');
  assert.equal(await nightlyBuild(time, other, builds), '20261224-13');
  await assert.rejects(nightlyBuild(time, builds, new Error('API unavailable')), /API unavailable/);
});

function writeArtifacts(workspace, result, wheelName = 'test.whl') {
  const auto = result.mode === 'auto';
  const directory = path.join(workspace, 'reports');
  fs.mkdirSync(directory, { recursive: true });
  fs.writeFileSync(path.join(directory, 'result.json'), JSON.stringify(result));
  fs.mkdirSync(path.join(directory, 'package/dist'), { recursive: true });
  fs.writeFileSync(path.join(directory, 'package/dist', wheelName), 'test wheel');
  fs.writeFileSync(path.join(directory, 'package/validation.json'), JSON.stringify({
    ...(result.pr === '' ? { wheel_filename: wheelName } : {}),
    wheel_sha256: result.wheel_sha256, runtime_ranks: 0,
    build_info: { source_sha256: result.source_sha256, megamoe: { enabled: !auto } },
  }));
  const deviceStages = expectedStages(result.world, result.mode).slice(2).filter(stage => stage !== 'megamoe');
  for (const stage of deviceStages) {
    const stageDir = path.join(directory, result.mode, stage);
    fs.mkdirSync(stageDir, { recursive: true });
    for (let rank = 0; rank < result.world; rank++) {
      const [machine, op, size, width] = stage.split('-');
      const dispatch = stage.startsWith('dispatch-');
      fs.writeFileSync(path.join(stageDir, `rank-${rank}.json`), JSON.stringify({
        rank, world_size: result.world, passed: true, source_sha256: result.source_sha256,
        ...(auto ? {
          machine_type: 'mesh_clos', selection_source: 'rootinfo', route: 'all', deduplication: op,
          tokens: 32, hidden: 7168, experts: 256, topk: 6, checks: dispatch ? 72 : 21, dtype: 'both',
          dispatch_checked: true, notify_checked: true, dispatch_dtype: size === 'fp8' ? 'fp8' : 'bf16',
          with_weights: !stage.endsWith('no-weights'),
        } : {
          tokens: Number(size.slice(1)), checks: 4, machine_type: machine,
          hidden: width ? Number(width.slice(1)) : 7168,
          transport: machine === 'mesh_pcie' ? 'mte' : 'udma', check: op,
          selection_source: machine === 'mesh_pcie' ? 'rootinfo' : 'explicit',
        }),
      }));
    }
  }
  if (auto) return;
  writeMegaMoE(directory, result, 'auto', 'mte_optimized');
}

function writeMegaMoE(directory, result, communication, backend) {
  const accuracy = Array.from({ length: result.world }, (_, rank) => ({
    rank, backend, total_tokens: 32, checked_token_count: 32, passed: true,
    counts_equal: true, cumulative_counts_equal: true,
  }));
  for (let rank = 0; rank < result.world; rank++) {
    const directoryForRank = path.join(directory, 'megamoe', `rank_${rank}`);
    fs.mkdirSync(path.join(directoryForRank, 'bs_32'), { recursive: true });
    fs.writeFileSync(path.join(directoryForRank, 'manifest.json'), JSON.stringify({
      rank, ep_size: result.world, mode: 'accuracy', input: 'bf16', routing: 'balanced',
      api: 'fp8_fp4_mega_moe', device_communication: communication,
      build: { source_sha256: result.source_sha256, megamoe: { enabled: true } },
      config: { model: { hidden: 1024, intermediate_hidden: 256, num_experts: 8, num_topk: 2, num_shared_experts: 0 } },
    }));
    fs.writeFileSync(path.join(directoryForRank, 'bs_32', 'accuracy.json'), JSON.stringify(accuracy));
  }
}

test('MegaMoE auto requires a consistent MTE backend in every rank report', async t => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-megamoe-'));
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));
  const result = report();
  const directory = path.join(workspace, 'reports');
  writeArtifacts(workspace, result);
  const m = mocks();
  m.env = { ...env, GITHUB_WORKSPACE: workspace };
  for (const backend of ['mte_optimized', 'mte_legacy']) {
    writeMegaMoE(directory, result, 'auto', backend);
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'success');
  }
  for (const [communication, backend] of [
    ['auto', undefined], ['auto', 'urma'], ['auto', 'unknown'], ['shmem_mte', 'urma'], ['unknown', 'mte_optimized'],
  ]) {
    writeMegaMoE(directory, result, communication, backend);
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.failures.at(-1), /Invalid MegaMoE/);
  }
  writeMegaMoE(directory, result, 'auto', 'mte_optimized');
  const file = path.join(directory, 'megamoe/rank_1/bs_32/accuracy.json');
  const rows = JSON.parse(fs.readFileSync(file, 'utf8'));
  // First disagree within one file, then make that whole file disagree with rank 0.
  for (const row of rows) {
    row.backend = 'mte_legacy';
    fs.writeFileSync(file, JSON.stringify(rows));
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.failures.at(-1), /MegaMoE backend.*rank 1/);
  }
});

test('only Nightly points to the archived CANN log when the test report is missing', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-daily-log-'));
  try {
    const m = mocks();
    m.env = { ...env, CI_PR: '', CI_A5_RESULT: 'failure', GITHUB_WORKSPACE: workspace };
    const summaries = [];
    m.core.summary.addRaw = function (text) { summaries.push(text); return this; };
    const reports = path.join(workspace, 'reports');
    fs.mkdirSync(reports);
    await finalizeDaily(m);
    assert.match(m.failures.at(-1), /Missing report for this attempt/);

    fs.writeFileSync(path.join(reports, 'daily-cann.log'), 'installer output');
    await finalizeDaily(m);
    assert.match(m.failures.at(-1), /daily-cann\.log/);
    assert.equal(summaries.at(-1), `failure: ${m.failures.at(-1)}`);
    assert.deepEqual(m.statuses, []);

    await finalizeDaily({ core: m.core, env: { ...m.env, CI_DOWNLOAD_RESULT: 'failure' } });
    assert.match(m.failures.at(-1), /artifact download did not succeed/);
    await finalize({ ...m, env: { ...m.env, CI_PR: env.CI_PR } });
    assert.match(m.failures.at(-1), /Missing report for this attempt/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('default branch runs verify archived evidence without writing PR gate statuses', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-main-npu-'));
  try {
    const m = mocks();
    m.github.rest.pulls.get = async () => assert.fail('Looked up a PR');
    m.github.rest.repos.getBranch = async () => assert.fail('Looked up a moving branch tip');
    m.env = { ...env, CI_PR: '', CI_HEAD_SHA: env.CI_TRUSTED_SHA, GITHUB_WORKSPACE: workspace };
    writeArtifacts(workspace, { ...report(), pr: '', head_sha: env.CI_TRUSTED_SHA });
    fs.writeFileSync(path.join(workspace, 'reports/daily-cann.log'), 'installed');
    await finalizeDaily({ core: m.core, env: m.env });
    assert.deepEqual(m.failures, []);
    const wheel = path.join(workspace, 'reports/package/dist/test.whl');
    fs.writeFileSync(wheel, 'different wheel');
    await finalizeDaily({ core: m.core, env: m.env });
    assert.match(m.failures.at(-1), /wheel checksum mismatch/);
    fs.writeFileSync(wheel, 'test wheel');
    fs.rmSync(path.join(workspace, 'reports/default/mesh_pcie-dispatch-t32/rank-0.json'));
    await finalizeDaily({ core: m.core, env: m.env });
    assert.match(m.failures.at(-1), /rank report count/);
    assert.deepEqual(m.statuses, []);
    assert.deepEqual(m.comments, []);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

function nightlyRetryMocks() {
  const m = mocks();
  const run = {
    head_repository: { id: 42 }, head_branch: 'main', head_sha: env.CI_HEAD_SHA,
    path: 'nightly.yml', event: 'workflow_dispatch', status: 'completed',
  };
  const prepare = { name: 'Prepare optional OBS uploads', conclusion: 'success' };
  const upload = { name: 'Upload the verified wheel to staging and nightly', conclusion: 'cancelled' };
  const jobs = [{ name: 'a5', conclusion: 'success' }, { name: 'summarize', steps: [prepare, upload] }];
  m.context.payload = { repository: { id: 42, default_branch: 'main' }, inputs: { retry_run_id: '100' } };
  m.env = { ...env, GITHUB_REPOSITORY: 'Ascend/DeepEP', GITHUB_WORKFLOW_REF: 'Ascend/DeepEP/nightly.yml@refs/heads/main' };
  m.core.info = () => {};
  m.github.rest.actions.getWorkflowRunAttempt = async () => ({ data: run });
  m.github.rest.actions.listJobsForWorkflowRunAttempt = async () => ({ data: { jobs } });
  m.github.rest.repos.getBranch = async () => assert.fail('Unexpected branch lookup');
  return { m, run, jobs, prepare, upload };
}

test('OBS retry still accepts failed uploads from earlier scheduled Nightly runs', async () => {
  const { m, run } = nightlyRetryMocks();
  run.event = 'schedule';
  assert.equal((await nightlyRetry(m)).GITHUB_RUN_ID, '100');
  run.event = 'pull_request';
  await assert.rejects(nightlyRetry(m), /completed Nightly run/);
});

test('OBS retry trims the input without accepting blank or malformed IDs', async () => {
  const { m } = nightlyRetryMocks();
  for (const [input, attempt] of [[' 100 ', '1'], ['\t100/2\r\n', '2']]) {
    m.context.payload.inputs.retry_run_id = input;
    const retry = await nightlyRetry(m);
    assert.equal(retry.GITHUB_RUN_ID, '100');
    assert.equal(retry.GITHUB_RUN_ATTEMPT, attempt);
    assert.equal(m.outputs.pattern, `deepep-100-${attempt}-default-*`);
  }
  for (const input of ['   ', '10 0', '100/ 2', '100/*']) {
    m.context.payload.inputs.retry_run_id = input;
    await assert.rejects(nightlyRetry(m), /run ID/);
  }
});

test('OBS retry accepts failed preparation only when A5 passed and the upload was skipped', async () => {
  const { m, jobs, prepare, upload } = nightlyRetryMocks();
  upload.conclusion = 'skipped';
  for (const status of ['failure', 'cancelled', 'timed_out']) {
    prepare.conclusion = status;
    assert.equal((await nightlyRetry(m)).GITHUB_RUN_ATTEMPT, '1');
  }
  for (const status of ['skipped', 'success']) {
    prepare.conclusion = status;
    await assert.rejects(nightlyRetry(m), /successful A5/);
  }
  prepare.conclusion = 'failure';
  jobs[0].conclusion = 'failure';
  await assert.rejects(nightlyRetry(m), /successful A5/);
  jobs[0].conclusion = 'success';
  jobs[1].steps = [prepare];
  await assert.rejects(nightlyRetry(m), /successful A5/);
});

test('OBS preparation failure on a rerun requires the original SHA at the default branch head', async () => {
  const { m, run, prepare, upload } = nightlyRetryMocks();
  m.context.payload.inputs.retry_run_id = '100/2';
  prepare.conclusion = 'failure';
  upload.conclusion = 'skipped';
  const branch = { name: 'main', commit: { sha: env.CI_BASE_SHA } };
  m.github.rest.repos.getBranch = async input => {
    assert.equal(input.branch, 'main');
    return { data: branch };
  };
  await assert.rejects(nightlyRetry(m), /default branch head/);
  branch.commit.sha = run.head_sha;
  branch.name = 'renamed';
  await assert.rejects(nightlyRetry(m), /default branch head/);
  assert.deepEqual(m.outputs, {});
  branch.name = 'main';
  assert.equal((await nightlyRetry(m)).GITHUB_RUN_ATTEMPT, '2');
});

test('OBS retry binds the verified wheel to the requested Nightly attempt, even after main advances', async t => {
  const { m, run, jobs, upload } = nightlyRetryMocks();
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-retry-'));
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));
  await nightlyRetry(m);
  assert.deepEqual(m.outputs, { run_id: '100', pattern: 'deepep-100-1-default-*' });
  m.context.payload.inputs.retry_run_id = '100/2';
  const retry = await nightlyRetry(m);
  assert.equal(m.outputs.pattern, 'deepep-100-2-default-*');
  m.env = { ...m.env, CI_PR: '', GITHUB_RUN_ID: '101', GITHUB_RUN_ATTEMPT: '1', CI_A5_RESULT: 'skipped',
    GITHUB_WORKSPACE: workspace, CI_RETRY: JSON.stringify(retry) };
  await finalizeDaily(m);
  assert.match(m.failures.pop(), /Missing original Nightly reports/);
  const result = { ...report(), pr: '', base_sha: run.head_sha, trusted_sha: run.head_sha };
  writeArtifacts(workspace, result);
  // Older Nightly archives only identified MTE in the manifest.
  writeMegaMoE(path.join(workspace, 'reports'), result, 'shmem_mte');
  let heading;
  m.core.summary.addHeading = function (text) { heading = text; return this; };
  await finalizeDaily(m);
  assert.deepEqual(m.failures, []);
  assert.equal(m.outputs.runner_location, nightlyRunnerLocation());
  assert.ok(heading.includes(m.outputs.runner_location));
  writeArtifacts(workspace, { ...result, run_attempt: '1' });
  await finalizeDaily(m);
  assert.match(m.failures.pop(), /run_attempt/);

  for (const change of [
    { head_repository: { id: 1 } }, { head_branch: 'topic' }, { path: 'pr.yml' },
    { event: 'pull_request' }, { status: 'in_progress' },
  ]) {
    m.github.rest.actions.getWorkflowRunAttempt = async () => ({ data: { ...run, ...change } });
    await assert.rejects(nightlyRetry(m), /completed Nightly/);
  }
  m.github.rest.actions.getWorkflowRunAttempt = async () => ({ data: run });
  for (const [a5, obs] of [['failure', 'failure'], ['success', 'skipped'], ['success', 'success']]) {
    jobs[0].conclusion = a5;
    upload.conclusion = obs;
    await assert.rejects(nightlyRetry(m), /successful A5/);
  }
});

test('release verifies the pinned source and trusted CI separately before archiving', async t => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-release-'));
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));
  const m = releaseRequest();
  m.env = { ...m.env, CI_BASE_SHA: env.CI_HEAD_SHA, GITHUB_WORKSPACE: workspace };
  const result = { ...report(), pr: '', base_sha: env.CI_HEAD_SHA };
  const name = 'ascend_deepep-1.0.0.20261224-cp312-cp312-linux_x86_64.whl';
  writeArtifacts(workspace, result, name);
  await finalizeRelease(m);
  assert.deepEqual(m.failures, []);
  for (const key of ['head_sha', 'base_sha', 'trusted_sha']) {
    writeArtifacts(workspace, { ...result, [key]: 'c'.repeat(40) }, name);
    await finalizeRelease(m);
    assert.equal(m.failures.pop(), `Report identity mismatch: ${key}`);
  }
  writeArtifacts(workspace, result, name);
  m.env.CI_A5_RESULT = 'failure';
  await finalizeRelease(m);
  assert.match(m.failures.pop(), /NPU job did not succeed/);
  assert.deepEqual(m.statuses, []);
});

test('Nightly requires the original wheel filename even when the checksum matches', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-nightly-'));
  try {
    const m = mocks();
    m.env = { ...env, CI_PR: '', CI_HEAD_SHA: env.CI_TRUSTED_SHA, GITHUB_WORKSPACE: workspace };
    const name = 'ascend_deepep-0.1.0.dev20261224-1-cp312-cp312-linux_x86_64.whl';
    writeArtifacts(workspace, { ...report(), pr: '', head_sha: env.CI_TRUSTED_SHA }, name);
    const directory = path.join(workspace, 'reports/package');
    const wheel = path.join(directory, 'dist', name);
    const renamed = path.join(directory, 'dist', name.replace('-1-', '-2-'));
    fs.renameSync(wheel, renamed);
    await finalizeDaily(m);
    assert.match(m.failures.pop(), /wheel filename mismatch/);

    fs.renameSync(renamed, wheel);
    const record = path.join(directory, 'validation.json');
    const validation = JSON.parse(fs.readFileSync(record, 'utf8'));
    delete validation.wheel_filename;
    fs.writeFileSync(record, JSON.stringify(validation));
    await finalizeDaily(m);
    assert.match(m.failures.pop(), /wheel filename mismatch/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('each PR attempt posts one summary after publishing the gate for the tested SHA', async t => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-comment-'));
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));
  const m = mocks();
  m.env = { ...env, GITHUB_WORKSPACE: workspace };
  m.context.issue.number = 999; // workflow_dispatch targets the validated input, not an event issue.
  for (const attempt of ['1', '2']) {
    m.env.GITHUB_RUN_ATTEMPT = attempt;
    writeArtifacts(workspace, { ...report(), run_attempt: attempt });
    await finalize(m);
    assert.equal(m.comments.length, Number(attempt));
    const { body, ...target } = m.comments.at(-1);
    assert.deepEqual(target, { ...m.context.repo, issue_number: 8 });
    assert.match(body, /✅.*default.*EP2/);
    assert.ok(body.includes(env.CI_HEAD_SHA));
    assert.ok(body.includes(`https://github.com/owner/DeepEP/actions/runs/100/attempts/${attempt}`));
    for (const name of defaultContexts.slice(0, -1)) assert.ok(body.includes(name));
    assert.doesNotMatch(body, /Auto HT|\/run-npu-ci/);
  }
  assert.notEqual(m.comments[0].body, m.comments[1].body);
  assert.deepEqual(m.warnings, []);
});

test('a comment error only warns after the gate is published', async t => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-comment-'));
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));
  const m = mocks();
  m.env = { ...env, GITHUB_WORKSPACE: workspace };
  writeArtifacts(workspace, report());
  m.github.rest.issues.createComment = async () => {
    m.comments.push(m.statuses.at(-1).context);
    throw Object.assign(new Error('private API error'), { status: 403 });
  };
  await finalize(m);
  assert.deepEqual(m.comments, ['DeepEP / A5 HT']);
  assert.equal(m.statuses.at(-1).state, 'success');
  assert.deepEqual(m.failures, []);
  assert.match(m.warnings[0], /comment.*403/i);
  assert.doesNotMatch(m.warnings[0], /private API error/);

  m.github.rest.repos.createCommitStatus = async () => { throw new Error('status write failed'); };
  await assert.rejects(finalize(m), /status write failed/);
  assert.equal(m.comments.length, 1);
});

test('publish failures for missing artifacts, canceled jobs and changed PRs', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-gate-'));
  try {
    const m = mocks();
    m.env = { ...env, GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.deepEqual(m.statuses.map(s => s.context), defaultContexts);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.failures.at(-1), /Missing report/);
    assert.match(m.comments.at(-1).body, /报告/);
    m.statuses.length = 0;
    writeArtifacts(workspace, report());
    await finalize(m);
    assert.deepEqual(m.statuses.map(s => s.context), defaultContexts);
    assert.ok(m.statuses.every(status => status.state === 'success'));
    m.env.CI_A5_RESULT = 'cancelled';
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.comments.at(-1).body, /取消/);
    m.env.CI_A5_RESULT = 'success';
    m.pr.head.sha = 'f'.repeat(40);
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.equal(m.statuses.at(-1).sha, env.CI_HEAD_SHA);
    assert.match(m.comments.at(-1).body, /已过期/);
    assert.ok(m.comments.at(-1).body.includes(env.CI_HEAD_SHA));
    assert.ok(!m.comments.at(-1).body.includes(m.pr.head.sha));
    m.pr.head.sha = env.CI_HEAD_SHA;
    m.pr.base.ref = 'release';
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    m.pr.base.ref = 'main';
    const getBranch = m.github.rest.repos.getBranch;
    m.github.rest.repos.getBranch = async () => ({ data: { commit: { sha: 'c'.repeat(40) } } });
    await finalize(m);
    assert.ok(m.statuses.slice(-defaultContexts.length).every(s => s.state === 'success' && s.sha === env.CI_HEAD_SHA));
    assert.doesNotMatch(m.comments.at(-1).body, /已过期/);
    m.github.rest.repos.getBranch = getBranch;
    const rankReport = path.join(workspace, 'reports/default/mesh_pcie-combine-t257/rank-1.json');
    const rank = JSON.parse(fs.readFileSync(rankReport, 'utf8'));
    fs.writeFileSync(rankReport, JSON.stringify({ ...rank, transport: 'udma' }));
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /Invalid rank evidence/);
    assert.match(m.comments.at(-1).body, /报告校验失败.*mesh_pcie-combine-t257/);
    fs.rmSync(rankReport);
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /rank report count/);
    writeArtifacts(workspace, report());
    const megaReport = path.join(workspace, 'reports/megamoe/rank_1/bs_32/accuracy.json');
    const accuracy = JSON.parse(fs.readFileSync(megaReport, 'utf8'));
    accuracy[0].cumulative_counts_equal = false;
    fs.writeFileSync(megaReport, JSON.stringify(accuracy));
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /Invalid MegaMoE accuracy evidence/);
    assert.deepEqual(m.statuses.slice(-defaultContexts.length).filter(s => s.state === 'failure').map(s => s.context),
      ['DeepEP / MegaMoE', 'DeepEP / A5 HT']);
    writeArtifacts(workspace, report());
    fs.writeFileSync(path.join(workspace, 'reports/package/dist/test.whl'), 'wrong wheel');
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /checksum mismatch/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('report the failed stage while preserving completed diagnostics', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-gate-'));
  try {
    const result = report();
    result.status = 'failure';
    result.stages[2].status = 'failure';
    result.error = '@reviewer [untrusted](https://example.org)';
    writeArtifacts(workspace, result);
    const m = mocks();
    m.env = { ...env, CI_A5_RESULT: 'failure', GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.deepEqual(m.statuses.filter(s => s.state === 'failure').map(s => s.context),
      ['DeepEP / Mesh PCIe / Dispatch', 'DeepEP / A5 HT']);
    assert.match(m.statuses[1].description, /Failed at mesh_pcie-dispatch-t32/);
    assert.match(m.statuses[2].description, /2\/2 stages passed/);
    assert.match(m.comments[0].body, /❌.*default/);
    assert.match(m.comments[0].body, /mesh_pcie-dispatch-t32/);
    assert.doesNotMatch(m.comments[0].body, /@reviewer|untrusted/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('a timeout preserves completed checks and never passes unstarted cases', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-timeout-'));
  try {
    const result = report();
    const stage = 'global_clos-dispatch-t8192-h2816';
    result.status = 'failure';
    result.stages = result.stages.slice(0, result.stages.findIndex(s => s.name === stage) + 1);
    result.stages.at(-1).status = 'failure';
    writeArtifacts(workspace, result);
    const m = mocks();
    m.env = { ...env, CI_A5_RESULT: 'failure', GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.deepEqual(m.statuses.filter(s => s.state === 'success').map(s => s.context), defaultContexts.slice(0, 3));
    assert.match(m.statuses.at(-1).description, /global_clos-dispatch-t8192-h2816/);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.comments[0].body, /MegaMoE.*未验证/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('reports NPU selection failure and keeps the verified package successful', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-npu-wait-'));
  try {
    const result = report();
    result.status = 'failure';
    result.stages = result.stages.slice(0, 2);
    result.device_selection_failed = true;
    writeArtifacts(workspace, result);
    const m = mocks();
    m.env = { ...env, CI_A5_RESULT: 'failure', GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.equal(m.statuses[0].state, 'success');
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.statuses.at(-1).description, /need two OK or WARNING devices in one CPU locality/);
    assert.match(m.comments[0].body, /选卡失败/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('auto results stay separate from the required NPU gate', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-auto-'));
  try {
    const result = report('auto');
    writeArtifacts(workspace, result);
    const m = mocks();
    m.env = { ...env, GITHUB_WORKSPACE: workspace, CI_MODE: 'auto' };
    await finalize(m);
    assert.deepEqual(m.statuses.map(s => s.context), autoContexts);
    assert.ok(m.statuses.every(s => s.state === 'success'));
    assert.deepEqual(m.failures, []);
    assert.match(m.comments[0].body, /✅.*auto/);
    assert.match(m.comments[0].body, /Auto \/ Dispatch/);
    assert.doesNotMatch(m.comments[0].body, /MegaMoE|Global Clos|A5 HT/);

    result.status = 'failure';
    result.stages = result.stages.slice(0, 3);
    result.stages[2].status = 'failure';
    writeArtifacts(workspace, result);
    m.statuses.length = 0;
    m.env.CI_A5_RESULT = 'failure';
    await finalize(m);
    assert.deepEqual(m.statuses.map(status => status.state), ['success', 'failure', 'failure', 'failure']);
    assert.deepEqual(m.statuses.map(s => s.context), autoContexts);
    assert.match(m.statuses.at(-1).description, /dispatch-server/);
    assert.match(m.failures.at(-1), /dispatch-server/);
    assert.match(m.comments[1].body, /dispatch-server/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('a wrong-mode report or failed download fails only the requested gate', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-mode-'));
  try {
    for (const [mode, other, contexts] of [['auto', 'default', autoContexts], ['default', 'auto', defaultContexts]]) {
      const m = mocks();
      m.env = { ...env, CI_MODE: mode, GITHUB_WORKSPACE: workspace };
      writeArtifacts(workspace, report(other));
      await finalize(m);
      assert.deepEqual(m.statuses.map(s => s.context), contexts);
      assert.ok(m.statuses.every(s => s.state === 'failure'));
      assert.match(m.failures.at(-1), /identity mismatch: mode/);
      assert.match(m.comments[0].body, /未取得可验证的 NPU 报告/);
      assert.doesNotMatch(m.comments[0].body, /EP2|通过数/);
      m.statuses.length = 0;
      m.env.CI_DOWNLOAD_RESULT = 'failure';
      writeArtifacts(workspace, report(mode));
      await finalize(m);
      assert.deepEqual(m.statuses.map(s => s.context), contexts);
      assert.ok(m.statuses.every(s => s.state === 'failure'));
      assert.match(m.failures.at(-1), /download did not succeed/);
      assert.match(m.comments[1].body, /报告下载失败/);
    }
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('Auto EP8 needs rank as well as server deduplication', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-auto-'));
  try {
    const m = mocks();
    m.env = { ...env, CI_MODE: 'auto', GITHUB_WORKSPACE: workspace };
    writeArtifacts(workspace, report('auto', 8));
    await finalize(m);
    assert.deepEqual(m.statuses.map(s => s.context), autoContexts);
    assert.equal(m.statuses[1].description, '2/2 stages passed');
    assert.equal(m.statuses[2].description, '6/6 stages passed');
    assert.equal(m.statuses.at(-1).state, 'success');
    const dir = path.join(workspace, 'reports/auto/combine-rank-fp8');
    const file = path.join(dir, 'rank-7.json');
    const valid = JSON.parse(fs.readFileSync(file, 'utf8'));
    for (const mutation of [
      { checks: 1 }, { selection_source: 'explicit' }, { machine_type: 'mesh_pcie' },
      { dispatch_checked: false }, { notify_checked: false }, { deduplication: 'server' },
      { dispatch_dtype: 'bf16' }, { with_weights: false },
    ]) {
      fs.writeFileSync(file, JSON.stringify({ ...valid, ...mutation }));
      await finalize(m);
      assert.equal(m.statuses.at(-1).state, 'failure');
      assert.match(m.statuses.at(-1).description, /combine-rank-fp8/);
    }
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('Direct validates selection source, machine, transport and shape for each case', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-direct-'));
  try {
    const m = mocks();
    m.env = { ...env, GITHUB_WORKSPACE: workspace };
    writeArtifacts(workspace, report('default', 4));
    const directory = path.join(workspace, 'reports/default');
    for (const [stage, validSource, wrongSource] of [
      ['mesh_pcie-combine-t32', 'dcmi_board_rule', 'explicit'],
      ['global_clos-combine-t8192-h2816', 'explicit', 'rootinfo'],
    ]) {
      const file = path.join(directory, stage, 'rank-3.json');
      const rank = JSON.parse(fs.readFileSync(file, 'utf8'));
      for (const mutation of [
        { selection_source: undefined }, { selection_source: wrongSource },
        { hidden: undefined }, { hidden: 6144 },
      ]) {
        fs.writeFileSync(file, JSON.stringify({ ...rank, ...mutation }));
        await finalize(m);
        assert.equal(m.statuses.at(-1).state, 'failure');
        assert.ok(m.statuses.at(-1).description.includes(stage));
      }
      fs.writeFileSync(file, JSON.stringify({ ...rank, selection_source: validSource }));
      await finalize(m);
      assert.equal(m.statuses.at(-1).state, 'success');
    }
    const target = path.join(directory, 'global_clos-dispatch-t16384-h7168/rank-0.json');
    for (const wrong of ['mesh_pcie-dispatch-t257', 'global_clos-dispatch-t8192-h7168', 'global_clos-dispatch-t16384-h2816']) {
      fs.copyFileSync(path.join(directory, wrong, 'rank-0.json'), target);
      await finalize(m);
      assert.match(m.statuses.at(-1).description, /global_clos-dispatch-t16384-h7168/);
    }
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});
