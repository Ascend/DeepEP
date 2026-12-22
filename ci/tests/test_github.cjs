// Copyright (c) 2026, Lu Lu
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const {
  request, validateReport, expectedStages, markPending, dispatchFromComment, prepare, finalize,
  prepareDaily, finalizeDaily,
} = require('../github.cjs');

const env = {
  CI_PR: '8', CI_MODE: 'direct', CI_HEAD_SHA: 'a'.repeat(40), CI_BASE_SHA: 'b'.repeat(40),
  CI_TRUSTED_SHA: 'b'.repeat(40), CI_BASE_REF: 'main', GITHUB_RUN_ID: '100', GITHUB_RUN_ATTEMPT: '2',
  CI_A5_RESULT: 'success', CI_DOWNLOAD_RESULT: 'success',
};
function report(mode = 'direct', world = 2) {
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
  assert.throws(() => expectedStages(4, 'scoped'));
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
  const failures = [];
  const outputs = {};
  const pr = {
    state: 'open', draft: false, html_url: 'https://github.com/owner/DeepEP/pull/8',
    head: { sha: env.CI_HEAD_SHA, repo: { full_name: 'fork/DeepEP' } }, base: { ref: 'main' },
  };
  const github = { rest: {
    actions: { createWorkflowDispatch: async input => dispatches.push(input) },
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
    setFailed: message => failures.push(message), setOutput: (k, v) => { outputs[k] = v; },
    summary: { addHeading() { return this; }, addRaw() { return this; }, addTable() { return this; }, async write() {} },
  };
  const context = {
    actor: 'admin', ref: 'refs/heads/main', sha: env.CI_TRUSTED_SHA, repo: { owner: 'owner', repo: 'DeepEP' },
    serverUrl: 'https://github.com', runId: 100, issue: { number: 8 },
    payload: { pull_request: pr, comment: { body: '' } },
  };
  return { github, core, context, pr, dispatches, statuses, failures, outputs, env };
}

test('initialize only missing contexts on the PR head', async () => {
  const m = mocks();
  m.github.rest.repos.getCombinedStatusForRef = async () => ({
    data: { statuses: [{ context: 'DeepEP / A5 HT', state: 'success' }] },
  });
  await markPending(m);
  assert.equal(m.statuses.length, 9);
  assert.ok(m.statuses.every(status => status.sha === env.CI_HEAD_SHA && status.state === 'pending'));
  assert.ok(m.statuses.every(status => status.context !== 'DeepEP / A5 HT'));
  assert.ok(m.statuses.some(status => status.context.startsWith('DeepEP / Auto')));
});

test('one command and all legacy aliases trigger the same complete NPU workflow', async () => {
  for (const role_name of ['write', 'maintain']) {
    for (const command of ['/run-npu-ci', '/run-npu-ci quick', '/run-npu-ci full', '/run-npu-ci auto']) {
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
        inputs: { pr_number: '8', requested_by: 'contributor' },
      }]);

      m.context.actor = 'github-actions[bot]';
      m.env = { ...env, CI_TRIGGERING_ACTOR: m.context.actor, CI_REQUESTED_BY: 'contributor' };
      await prepare(m);
      assert.equal(m.outputs.head_sha, env.CI_HEAD_SHA);
      assert.equal(m.statuses.length, 10);
      assert.equal(new Set(m.statuses.map(status => status.context)).size, 10);
    }
  }
});

test('comment dispatch requires a valid command, write access and a ready PR', async () => {
  const m = mocks();
  m.context.payload.comment.body = '/run-npu-ci unsupported';
  await dispatchFromComment(m);
  assert.equal(m.dispatches.length, 0);

  m.context.payload.comment.body = '/run-npu-ci quick';
  for (const permission of ['read', 'none']) {
    m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission } });
    await assert.rejects(dispatchFromComment(m), /write access/);
  }
  m.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'write' } });
  m.pr.draft = true;
  await assert.rejects(dispatchFromComment(m), /ready PR/);
  assert.equal(m.dispatches.length, 0);
});

test('prepare checks the current authorizer and default branch definition', async () => {
  const m = mocks();
  await prepare(m);
  assert.equal(m.outputs.head_sha, env.CI_HEAD_SHA);
  assert.equal(m.outputs.base_ref, 'main');
  assert.equal(m.statuses.length, 10);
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
  revoked.env = { ...env, CI_TRIGGERING_ACTOR: 'github-actions[bot]', CI_REQUESTED_BY: 'contributor' };
  revoked.github.rest.repos.getCollaboratorPermissionLevel = async () => ({ data: { permission: 'read' } });
  await assert.rejects(prepare(revoked), /write access/);
});

test('Daily authorizes the complete matrix only on the exact default branch revision', async () => {
  const m = mocks();
  m.github.rest.pulls.get = async () => assert.fail('Looked up a PR');
  m.github.rest.repos.getBranch = async () => assert.fail('Looked up a moving branch tip');
  m.env = { ...env, CI_PR: '' };
  await prepareDaily(m);
  assert.deepEqual(m.statuses, []);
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

function writeArtifacts(workspace, result) {
  const auto = result.mode === 'auto';
  const directory = path.join(workspace, 'reports', `deepep-100-2-${result.mode}`);
  fs.mkdirSync(directory, { recursive: true });
  fs.writeFileSync(path.join(directory, 'result.json'), JSON.stringify(result));
  fs.mkdirSync(path.join(directory, 'package/dist'), { recursive: true });
  fs.writeFileSync(path.join(directory, 'package/dist/test.whl'), 'test wheel');
  fs.writeFileSync(path.join(directory, 'package/validation.json'), JSON.stringify({
    wheel_sha256: result.wheel_sha256, runtime_ranks: 0,
    build_info: { source_sha256: result.source_sha256, megamoe: { enabled: !auto } },
  }));
  const deviceStages = expectedStages(result.world, result.mode).slice(2).filter(stage => stage !== 'megamoe');
  for (const stage of deviceStages) {
    const stageDir = path.join(directory, result.mode, stage);
    fs.mkdirSync(stageDir, { recursive: true });
    for (let rank = 0; rank < result.world; rank++) {
      const [machine, op, size] = stage.split('-');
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
          transport: machine === 'mesh_pcie' ? 'mte' : 'udma', check: op,
        }),
      }));
    }
  }
  if (auto) return;
  const accuracy = Array.from({ length: result.world }, (_, rank) => ({
    rank, total_tokens: 32, checked_token_count: 32, passed: true, counts_equal: true, cumulative_counts_equal: true,
  }));
  for (let rank = 0; rank < result.world; rank++) {
    const directoryForRank = path.join(directory, 'megamoe', `rank_${rank}`);
    fs.mkdirSync(path.join(directoryForRank, 'bs_32'), { recursive: true });
    fs.writeFileSync(path.join(directoryForRank, 'manifest.json'), JSON.stringify({
      rank, ep_size: result.world, mode: 'accuracy', input: 'bf16', routing: 'balanced',
      api: 'fp8_fp4_mega_moe', device_communication: 'shmem_mte',
      build: { source_sha256: result.source_sha256, megamoe: { enabled: true } },
      config: { model: { hidden: 1024, intermediate_hidden: 256, num_experts: 8, num_topk: 2, num_shared_experts: 0 } },
    }));
    fs.writeFileSync(path.join(directoryForRank, 'bs_32', 'accuracy.json'), JSON.stringify(accuracy));
  }
}

test('default branch runs verify archived evidence without writing PR gate statuses', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-main-npu-'));
  try {
    fs.mkdirSync(path.join(workspace, 'reports'));
    const m = mocks();
    m.github.rest.pulls.get = async () => assert.fail('Looked up a PR');
    m.github.rest.repos.getBranch = async () => assert.fail('Looked up a moving branch tip');
    m.env = { ...env, CI_PR: '', CI_HEAD_SHA: env.CI_TRUSTED_SHA, GITHUB_WORKSPACE: workspace };
    for (const mode of ['direct', 'auto']) writeArtifacts(workspace, { ...report(mode), pr: '', head_sha: env.CI_TRUSTED_SHA });
    await finalizeDaily({ core: m.core, env: m.env });
    assert.deepEqual(m.failures, []);
    fs.rmSync(path.join(workspace, 'reports/deepep-100-2-direct/direct/mesh_pcie-dispatch-t32/rank-0.json'));
    await finalizeDaily({ core: m.core, env: m.env });
    assert.match(m.failures.at(-1), /rank report count/);
    assert.deepEqual(m.statuses, []);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('publish failures for missing artifacts, canceled jobs and changed PRs', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-gate-'));
  try {
    fs.mkdirSync(path.join(workspace, 'reports'));
    const m = mocks();
    m.env = { ...env, GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    writeArtifacts(workspace, report());
    writeArtifacts(workspace, report('auto'));
    await finalize(m);
    assert.ok(m.statuses.slice(-10).every(status => status.state === 'success'));
    assert.equal(m.statuses.at(-1).context, 'DeepEP / A5 HT');
    m.env.CI_A5_RESULT = 'cancelled';
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    m.env.CI_A5_RESULT = 'success';
    m.pr.head.sha = 'f'.repeat(40);
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.equal(m.statuses.at(-1).sha, env.CI_HEAD_SHA);
    m.pr.head.sha = env.CI_HEAD_SHA;
    m.pr.base.ref = 'release';
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    m.pr.base.ref = 'main';
    const rankReport = path.join(workspace, 'reports/deepep-100-2-direct/direct/mesh_pcie-combine-t257/rank-1.json');
    const rank = JSON.parse(fs.readFileSync(rankReport, 'utf8'));
    fs.writeFileSync(rankReport, JSON.stringify({ ...rank, transport: 'udma' }));
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /Invalid rank evidence/);
    fs.rmSync(rankReport);
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /rank report count/);
    writeArtifacts(workspace, report());
    const megaReport = path.join(workspace, 'reports/deepep-100-2-direct/megamoe/rank_1/bs_32/accuracy.json');
    const accuracy = JSON.parse(fs.readFileSync(megaReport, 'utf8'));
    accuracy[0].cumulative_counts_equal = false;
    fs.writeFileSync(megaReport, JSON.stringify(accuracy));
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /Invalid MegaMoE accuracy evidence/);
    assert.deepEqual(m.statuses.slice(-10).filter(s => s.state === 'failure').map(s => s.context),
      ['DeepEP / MegaMoE', 'DeepEP / A5 HT']);
    writeArtifacts(workspace, report());
    fs.writeFileSync(path.join(workspace, 'reports/deepep-100-2-direct/package/dist/test.whl'), 'wrong wheel');
    await finalize(m);
    assert.match(m.statuses.at(-1).description, /checksum mismatch/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('report the failed stage while preserving completed diagnostics', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-gate-'));
  try {
    fs.mkdirSync(path.join(workspace, 'reports'));
    const result = report();
    result.status = 'failure';
    result.stages[2].status = 'failure';
    writeArtifacts(workspace, result);
    writeArtifacts(workspace, report('auto'));
    const m = mocks();
    m.env = { ...env, CI_A5_RESULT: 'failure', GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.deepEqual(m.statuses.filter(s => s.state === 'failure').map(s => s.context),
      ['DeepEP / Mesh PCIe / Dispatch', 'DeepEP / A5 HT']);
    assert.match(m.statuses[1].description, /Failed at mesh_pcie-dispatch-t32/);
    assert.match(m.statuses[2].description, /2\/2 stages passed/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('reports NPU selection failure and keeps the verified package successful', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-npu-wait-'));
  try {
    fs.mkdirSync(path.join(workspace, 'reports'));
    const result = report();
    result.status = 'failure';
    result.stages = result.stages.slice(0, 2);
    result.device_selection_failed = true;
    writeArtifacts(workspace, result);
    writeArtifacts(workspace, report('auto'));
    const m = mocks();
    m.env = { ...env, CI_A5_RESULT: 'failure', GITHUB_WORKSPACE: workspace };
    await finalize(m);
    assert.equal(m.statuses[0].state, 'success');
    assert.equal(m.statuses.at(-1).state, 'failure');
    assert.match(m.statuses.at(-1).description, /need two OK or WARNING devices in one CPU locality/);
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});

test('both suites are mandatory and EP8 needs rank as well as server deduplication', async () => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'deepep-complete-'));
  try {
    const m = mocks();
    m.env = { ...env, GITHUB_WORKSPACE: workspace };
    writeArtifacts(workspace, report('direct', 4));
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'failure');
    writeArtifacts(workspace, report('auto', 8));
    await finalize(m);
    assert.equal(m.statuses.at(-1).state, 'success');
    const dir = path.join(workspace, 'reports/deepep-100-2-auto/auto/combine-rank-fp8');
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
    fs.writeFileSync(file, JSON.stringify(valid));
    const direct = path.join(workspace, 'reports/deepep-100-2-direct/direct');
    const target = path.join(direct, 'global_clos-dispatch-t257/rank-0.json');
    for (const wrong of ['mesh_pcie-dispatch-t257', 'global_clos-dispatch-t32']) {
      fs.copyFileSync(path.join(direct, wrong, 'rank-0.json'), target);
      await finalize(m);
      assert.match(m.statuses.at(-1).description, /global_clos-dispatch-t257/);
    }
  } finally {
    fs.rmSync(workspace, { recursive: true, force: true });
  }
});
