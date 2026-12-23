// Copyright (c) 2026, Lu Lu
const test = require('node:test');
const assert = require('node:assert/strict');
const timers = require('node:timers/promises');
const { canRecheckFromComment, checkLinkedIssues } = require('../linked_issue.cjs');

const check = 'DeepEP / Linked Issue';
const repo = { owner: 'owner', repo: 'DeepEP' };
const repository = { default_branch: 'main' };
const issue = { url: 'https://github.com/owner/DeepEP/issues/1', repository: { id: 'local' } };
const foreign = { url: 'https://github.com/other/DeepEP/issues/1', repository: { id: 'other' } };
const actionsBot = { __typename: 'Bot', login: 'github-actions' };
const previousSuccess = { state: 'SUCCESS', targetUrl: issue.url, creator: actionsBot };

function pull(number, descriptionIssues, previous = null) {
  return {
    number, url: `https://github.com/owner/DeepEP/pull/${number}`, headRefOid: `sha-${number}`,
    baseRefName: 'main', descriptionIssues, sidebarIssues: [],
    commits: { nodes: [{ commit: { status: { context: previous } } }] },
  };
}

function fixture(...pages) {
  const writes = [];
  const lookups = [];
  const branches = new Set(['main']);
  const checked = [];
  const event = { number: 1, state: 'open', base: { ref: 'main' }, head: { sha: 'sha-1' } };
  const current = { ...event };
  const github = {
    async graphql(query, variables) {
      if (query.includes('query BranchCI')) {
        assert.match(query, /ref\(qualifiedName: \$ref\)/);
        assert.match(query, /contract: object\(expression: \$path\)/);
        const name = variables.ref.slice('refs/heads/'.length);
        assert.deepEqual(variables, {
          ...repo, ref: `refs/heads/${name}`, path: `refs/heads/${name}:.github/workflows/ci-contract.yml`,
        });
        checked.push(name);
        return { repository: { ref: { name }, contract: branches.has(name) ? { __typename: 'Blob' } : null } };
      }
      return github.links(query, variables);
    },
    async links(query, variables) {
      assert.match(query, /states: OPEN\)/);
      assert.match(query, /\bbaseRefName\b/);
      assert.match(query, /closingIssuesReferences\(/);
      assert.match(query, /creator\s*\{\s*__typename\s+login\s*\}/);
      assert.doesNotMatch(query, /(?:excludeUserLinked|userLinkedOnly):\s*true/);
      assert.equal(variables.check, check);
      const i = Number(variables.after);
      const pageInfo = { hasNextPage: i + 1 < pages.length, endCursor: String(i + 1) };
      const nodes = pages[i]?.map(row => {
        if (!row) return null;
        const { descriptionIssues, sidebarIssues, ...pr } = row;
        return { closingIssuesReferences: { nodes: [...descriptionIssues, ...sidebarIssues] }, ...pr };
      }) ?? null;
      return { repository: { id: 'local', pullRequests: { nodes, pageInfo } } };
    },
    rest: {
      repos: { createCommitStatus: async args => writes.push(args) },
      pulls: {
        async get(args) {
          lookups.push(args);
          return { data: current };
        },
      },
    },
  };
  const context = { repo, eventName: 'pull_request_target', payload: { repository, pull_request: event } };
  const logs = [];
  const core = { info: line => logs.push(line), warning: line => logs.push(line) };
  const run = () => checkLinkedIssues({ github, context, core });
  return { github, context, core, current, writes, lookups, logs, run, branches, checked, target: event };
}

function manualFixture(pr) {
  const f = fixture([pull(2, [issue]), pr]);
  const { github, context } = f;
  context.eventName = 'workflow_dispatch';
  context.payload = { repository, inputs: { pr_number: String(pr.number) } };
  context.sha = 'main-sha';
  const target = { number: pr.number, state: 'open', base: { ref: pr.baseRefName }, head: { sha: pr.headRefOid } };
  github.rest.pulls = {
    async get(args) {
      assert.deepEqual(args, { ...repo, pull_number: pr.number });
      return { data: target };
    },
  };
  return { ...f, target };
}

function commentFixture(pr, permission = 'write') {
  const f = manualFixture(pr);
  const { github, context, core } = f;
  context.eventName = 'issue_comment';
  context.actor = 'rerun-actor';
  context.payload = {
    repository,
    action: 'created',
    issue: { number: pr.number, state: 'open', pull_request: {} },
    comment: { body: '  /check-issue\n', user: { login: 'comment-author' } },
  };
  github.rest.repos.getCollaboratorPermissionLevel = async args => {
    assert.deepEqual(args, { ...repo, username: 'comment-author' });
    return { data: { permission } };
  };
  const authorize = () => canRecheckFromComment({ github, context, core });
  return { ...f, payload: context.payload, authorize };
}

function automaticFixture(pr) {
  const f = fixture([pr]);
  f.target.base.ref = pr.baseRefName;
  return f;
}

test('all triggers skip a base without ci-contract.yml before querying links or writing pending', async () => {
  for (const create of [automaticFixture, manualFixture, commentFixture]) {
    for (const branch of ['main', 'feat/roce-support']) {
      const pr = { ...pull(1, [], previousSuccess), baseRefName: branch };
      const { github, branches, run, checked, writes, logs } = create(pr);
      branches.delete(branch);
      github.links = assert.fail;
      await run();
      assert.deepEqual(checked, [branch]);
      assert.deepEqual(writes, []);
      assert.match(logs[0], /Skipping PR #1.*ci-contract\.yml/);
    }
  }
});

test('all triggers check a non-default base with CI and suggest only the sidebar', async () => {
  for (const create of [automaticFixture, manualFixture, commentFixture]) {
    const pr = { ...pull(1, []), baseRefName: 'release/v2' };
    const { branches, run, checked, writes } = create(pr);
    branches.add(pr.baseRefName);
    await run();
    assert.deepEqual(checked, [pr.baseRefName]);
    assert.deepEqual(writes.map(s => s.state), create === automaticFixture ? ['failure'] : ['pending', 'failure']);
    assert.match(writes.at(-1).description, /Development/);
    assert.doesNotMatch(writes.at(-1).description, /Closes/);
    pr.sidebarIssues = [issue];
    await run();
    assert.equal(writes.at(-1).state, 'success');
  }
});

test('a missing branch, incomplete response or API error cannot disable the check', async () => {
  for (const response of [{ ref: null, contract: null }, { ref: { name: 'main' } }, null]) {
    const { github, run, writes } = manualFixture(pull(1, [], previousSuccess));
    github.graphql = async () => {
      if (!response) throw Object.assign(new Error('access denied'), { status: 403 });
      return { repository: response };
    };
    await assert.rejects(run, /Cannot verify|access denied/);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'error']]);
  }
});

test('only enabled bases sharing the selected SHA count, checking each branch once', async () => {
  const linked = pull(1, [issue]);
  const other = { ...pull(2, []), baseRefName: 'release/v2', headRefOid: linked.headRefOid };
  const skipped = { ...pull(3, [null]), baseRefName: 'no-ci', headRefOid: linked.headRefOid };
  const unrelated = { ...pull(4, []), baseRefName: 'unrelated' };
  for (const enabled of [false, true]) {
    const { run, branches, checked, writes } = fixture([other, skipped, unrelated],
      [linked, { ...skipped, number: 5 }]);
    if (enabled) branches.add(other.baseRefName);
    await run();
    assert.deepEqual(checked, ['main', 'release/v2', 'no-ci']);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', enabled ? 'failure' : 'success']]);
    if (enabled) assert.equal(writes[0].target_url, other.url);
  }
});

test('a retargeted PR cannot publish a result based on its previous branch', async () => {
  for (const create of [automaticFixture, manualFixture]) {
    const pr = pull(1, [issue]);
    const { current, run, writes } = create(pr);
    pr.baseRefName = 'other';
    current.base = { ref: pr.baseRefName };
    if (create === automaticFixture) {
      await run();
      assert.deepEqual(writes, []);
    } else {
      await assert.rejects(run, /No open PR/);
      assert.deepEqual(writes.map(s => s.state), ['pending', 'error']);
    }
  }
});

test('only a new standalone command on an open PR reaches the permission lookup', async () => {
  const { github, payload, authorize } = commentFixture(pull(1, []));
  github.rest.repos.getCollaboratorPermissionLevel = assert.fail;
  const { comment, issue } = payload;
  for (const body of ['', '/check-issue 2', '/check-issue\nCloses #1', '> /check-issue', '/CHECK-ISSUE']) {
    payload.comment = { ...comment, body };
    assert.equal(await authorize(), false);
  }
  payload.comment = comment;
  for (const change of [
    { action: 'edited' }, { action: 'deleted' }, { issue: { number: 1, state: 'open' } },
    { issue: { ...issue, state: 'closed' } }, { comment: { ...comment, user: null } },
  ]) {
    Object.assign(payload, { action: 'created', issue, comment }, change);
    assert.equal(await authorize(), false);
  }
});

test('comment authorization requires write access and fails closed on permission lookup errors', async () => {
  for (const permission of ['read', 'none', null]) {
    const { authorize, logs, writes } = commentFixture(pull(1, []), permission);
    assert.equal(await authorize(), false);
    assert.match(logs[0], /\/check-issue.*write access/i);
    assert.deepEqual(writes, []);
  }
  const { github, authorize } = commentFixture(pull(1, []));
  github.rest.repos.getCollaboratorPermissionLevel = async () => { throw new Error('permission unavailable'); };
  await assert.rejects(authorize, /permission unavailable/);
});

test('a comment rechecks the current PR head after a sidebar link or unlink', async () => {
  for (const permission of ['write', 'admin']) {
    const pr = pull(33, [], previousSuccess);
    if (permission === 'write') pr.sidebarIssues = [issue];
    const { authorize, run, writes } = commentFixture(pr, permission);
    assert.equal(await authorize(), true);
    await run();
    assert.deepEqual(writes.map(s => s.state), ['pending', pr.sidebarIssues.length ? 'success' : 'failure']);
    assert.ok(writes.every(s => s.sha === pr.headRefOid && s.context === check));
  }
});

test('a comment skips closed PRs without checking the branch or writing statuses', async () => {
  const { authorize, target, github, run, writes, logs } = commentFixture(pull(33, [issue]));
  assert.equal(await authorize(), true);
  target.state = 'closed';
  github.graphql = assert.fail;
  await run();
  assert.match(logs[0], /Skipping .*closed PR #33/i);
  assert.deepEqual(writes, []);
});

test('a comment still rejects a mismatched or incomplete PR response', async () => {
  for (const change of [{ number: 9, state: 'closed' }, { base: {} }, { head: {} }]) {
    const { target, run, writes } = commentFixture(pull(33, [issue]));
    Object.assign(target, change);
    await assert.rejects(run, /Expected an open PR #33/);
    assert.deepEqual(writes, []);
  }
});

test('a comment finishes pending on the original head when the query fails or the head changes', async () => {
  for (const changed of [false, true]) {
    const pr = pull(33, [issue]);
    const { authorize, github, run, writes } = commentFixture(pr);
    assert.equal(await authorize(), true);
    if (changed) pr.headRefOid = 'replacement';
    else github.links = async () => { throw new Error('query failed'); };
    await assert.rejects(run, changed ? /head changed/ : /query failed/);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-33', 'pending'], ['sha-33', 'error']]);
  }
});

test('only resolved same-repository issues count, including links on later pages', async () => {
  const empty = pull(1, []);
  empty.body = 'See #1, Closes #999999';
  const { context, run, writes } = fixture([empty, pull(2, [foreign])], [pull(3, [foreign, issue])]);
  for (const number of [1, 2, 3]) {
    context.payload.pull_request.number = number;
    await run();
  }
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [
    ['sha-1', 'failure'], ['sha-2', 'failure'], ['sha-3', 'success'],
  ]);
  assert.ok(writes.every(s => s.context === check && s.owner === repo.owner && s.repo === repo.repo));
  assert.match(writes[0].description, /Closes .*Development/);
  assert.equal(writes[2].target_url, issue.url);
});

test('a PR event checks only the current head of that PR', async () => {
  const { run, context, writes } = fixture([pull(1, []), pull(2, [issue])]);
  context.eventName = 'pull_request_target';
  Object.assign(context.payload.pull_request, { number: 2, head: { sha: 'outdated' } });
  await run();
  assert.deepEqual(writes.map(s => s.sha), ['sha-2']);
});

test('a successful automatic check makes no extra REST lookup', async () => {
  const { run, writes, lookups } = fixture([pull(1, [issue])]);
  await run();
  assert.deepEqual(lookups, []);
  assert.equal(writes[0].state, 'success');
});

test('a stale automatic check exits cleanly without writing to the old or new commit', async () => {
  for (const change of [{ state: 'closed' }, { base: { ref: 'dev' } }, { head: { sha: 'new' } }]) {
    const { github, current, run, writes, lookups } = fixture([pull(2, [])]);
    Object.assign(current, change);
    if (change.head) github.graphql = async () => { throw new Error('lookup failed'); };
    await run();
    assert.deepEqual(lookups, [{ ...repo, pull_number: 1 }]);
    assert.deepEqual(writes, []);
  }
});

test('a failed automatic check reports error when REST confirms the same head', async () => {
  const { github, run, writes, lookups } = fixture();
  github.graphql = async () => { throw new Error('lookup failed'); };
  await assert.rejects(run, /lookup failed/);
  assert.deepEqual(lookups, [{ ...repo, pull_number: 1 }]);
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'error']]);
});

test('invalid or missing manual targets never receive a status', async () => {
  const { run, context, writes, github, target } = manualFixture(pull(1, []));
  for (const number of [undefined, '', '0', 'abc']) {
    context.payload.inputs.pr_number = number;
    await assert.rejects(run, /PR/);
  }
  context.payload.inputs.pr_number = '1';
  for (const change of [{ state: 'closed' }, { base: {} }, { number: 2 }, { head: {} }]) {
    github.rest.pulls.get = async () => ({ data: { ...target, ...change } });
    await assert.rejects(run, /PR/);
  }
  github.rest.pulls.get = async () => { throw new Error('not found'); };
  await assert.rejects(run, /not found/);
  assert.equal(writes.length, 0);
});

test('manual and comment rechecks retry transient PR lookups before writing pending', async t => {
  const delays = [];
  t.mock.method(timers, 'setTimeout', async ms => delays.push(ms));
  for (const create of [manualFixture, commentFixture]) {
    const { github, run, writes } = create(pull(33, [], previousSuccess));
    const get = github.rest.pulls.get;
    const errors = [{ status: 503 }, { code: 'ECONNRESET' }];
    github.rest.pulls.get = async args => {
      assert.deepEqual(writes, []);
      if (errors.length) throw Object.assign(new Error('transient'), errors.shift());
      return get(args);
    };
    await run();
    assert.deepEqual(delays.splice(0), [1000, 2000]);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-33', 'pending'], ['sha-33', 'failure']]);
  }
});

test('failed PR lookups stop after bounded retries without checking links or writing statuses', async t => {
  t.mock.method(timers, 'setTimeout', async () => {});
  for (const [status, expected] of [[503, 3], [403, 1], [404, 1]]) {
    const { github, run, writes } = manualFixture(pull(33, [], previousSuccess));
    github.graphql = assert.fail;
    let attempts = 0;
    github.rest.pulls.get = async () => {
      attempts++;
      throw Object.assign(new Error('lookup failed'), { status });
    };
    await assert.rejects(run, /lookup failed/);
    assert.equal(attempts, expected);
    assert.deepEqual(writes, []);
  }
});

test('manual recheck replaces a previous success even if the issue query fails', async () => {
  const { github, run, writes } = manualFixture(pull(1, [], previousSuccess));
  github.links = async () => {
    assert.deepEqual(writes.map(s => s.state), ['pending']);
    throw new Error('lookup failed');
  };
  await assert.rejects(run, /lookup failed/);
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'pending'], ['sha-1', 'error']]);
  assert.ok(writes.every(s => s.context === check));
});

test('manual recheck finishes even if the query still returns the previous success', async () => {
  for (const linked of [true, false]) {
    const pr = pull(1, [], previousSuccess);
    if (linked) pr.sidebarIssues = [issue];
    const { run, writes } = manualFixture(pr);
    await run();
    assert.deepEqual(writes.map(s => s.state), ['pending', linked ? 'success' : 'failure']);
    assert.ok(writes.every(s => s.sha === pr.headRefOid && s.context === check));
  }
});

test('manual recheck does not leave the previous success after one failed write', async () => {
  for (const [failed, remaining] of [['pending', 'error'], ['failure', 'pending']]) {
    const { github, run, writes } = manualFixture(pull(1, [], previousSuccess));
    github.rest.repos.createCommitStatus = async entry => {
      if (entry.state === failed) throw new Error('write failed');
      writes.push(entry);
    };
    await assert.rejects(run, /write failed/);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', remaining]]);
  }
});

test('manual recheck does not publish a result for a different head', async () => {
  const { run, writes, target } = manualFixture(pull(1, [issue]));
  target.head.sha = 'old-sha';
  await assert.rejects(run, /changed/);
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['old-sha', 'pending'], ['old-sha', 'error']]);
});

test('a manual check closes pending on its original SHA when the PR leaves the open list', async () => {
  const { github, run, writes } = manualFixture(pull(1, [issue]));
  github.graphql = fixture([]).github.graphql;
  await assert.rejects(run, /No open PR/);
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'pending'], ['sha-1', 'error']]);
});

test('a local sidebar link is sufficient even if the description only links another repository', async () => {
  for (const links of [[], [foreign]]) {
    const pr = pull(1, links);
    pr.sidebarIssues = [issue];
    const { run, writes } = fixture([pr]);
    await run();
    assert.equal(writes[0].state, 'success');
    assert.equal(writes[0].target_url, issue.url);
  }
});

test('a foreign sidebar link alone does not count', async () => {
  const pr = pull(1, []);
  pr.sidebarIssues = [foreign];
  const { run, writes } = fixture([pr]);
  await run();
  assert.equal(writes[0].state, 'failure');
});

test('removing a description link leaves a sidebar link valid until the last link is removed', async () => {
  const pr = pull(1, []);
  const other = { ...issue, url: 'https://github.com/owner/DeepEP/issues/2' };
  const { run, writes, context } = fixture([pr]);
  context.eventName = 'pull_request_target';
  context.payload.action = 'edited';
  async function refresh(descriptionIssues, sidebarIssues) {
    pr.descriptionIssues = descriptionIssues;
    pr.sidebarIssues = sidebarIssues;
    await run();
    const status = writes.at(-1);
    pr.commits.nodes[0].commit.status.context = {
      state: status.state.toUpperCase(), targetUrl: status.target_url, creator: actionsBot,
    };
    await run();
  }
  await refresh([], []);
  await refresh([issue], []);
  await refresh([issue], [other]);
  await refresh([], [other]);
  await refresh([], []);
  assert.deepEqual(writes.map(s => s.state), ['failure', 'success', 'success', 'pending', 'failure']);
  assert.equal(writes[1].target_url, issue.url);
  assert.equal(writes[2].target_url, other.url);
  assert.ok(writes.every(s => s.sha === pr.headRefOid));
});

test('losing the last link leaves the current head pending if all failure writes fail', async t => {
  t.mock.method(timers, 'setTimeout', async () => {});
  const { github, context, run, writes } = fixture([pull(1, [], previousSuccess)]);
  context.payload.pull_request.head = { sha: 'old-event-sha' };
  const attempts = [];
  github.rest.repos.createCommitStatus = async entry => {
    assert.equal(entry.sha, 'sha-1');
    attempts.push(entry.state);
    if (entry.state === 'failure') throw Object.assign(new Error('unavailable'), { status: 503 });
    writes.push(entry);
  };
  await assert.rejects(run, /unavailable/);
  assert.deepEqual(attempts, ['pending', 'failure', 'failure', 'failure']);
  assert.deepEqual(writes.map(s => [s.sha, s.context, s.state]), [['sha-1', check, 'pending']]);
});

test('transient status errors retry only the failed write', async t => {
  t.mock.method(timers, 'setTimeout', async () => {});
  const { github, run, writes } = fixture([pull(1, [], previousSuccess)]);
  const errors = [{ status: 502 }, { code: 'ECONNRESET' }];
  github.rest.repos.createCommitStatus = async entry => {
    writes.push(entry);
    if (entry.state === 'failure' && errors.length) throw Object.assign(new Error('transient'), errors.shift());
  };
  await run();
  assert.deepEqual(writes.map(s => s.state), ['pending', 'failure', 'failure', 'failure']);
  assert.ok(writes.every(s => s.sha === 'sha-1' && s.context === check));
});

test('permission and validation errors are not retried', async () => {
  for (const status of [403, 422]) {
    const { github, run, writes } = fixture([pull(1, [], previousSuccess)]);
    github.rest.repos.createCommitStatus = async entry => {
      writes.push(entry.state);
      if (entry.state === 'failure') throw Object.assign(new Error('rejected'), { status });
    };
    await assert.rejects(run, /rejected/);
    assert.deepEqual(writes, ['pending', 'failure']);
  }
});

test('an automatic check still publishes failure if the pending write fails', async () => {
  const { github, run, writes, logs } = fixture([pull(1, [], previousSuccess)]);
  github.rest.repos.createCommitStatus = async entry => {
    writes.push(entry);
    if (entry.state === 'pending') throw new Error('unavailable');
  };
  await run();
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'pending'], ['sha-1', 'failure']]);
  assert.match(logs.at(-1), /pending.*unavailable/i);
});

test('only the GitHub Actions bot can suppress an identical status update', async () => {
  for (const creator of [actionsBot, { ...actionsBot, __typename: 'User' }, { ...actionsBot, login: 'other' }]) {
    const { run, writes } = fixture([pull(1, [issue], { ...previousSuccess, creator })]);
    await run();
    assert.equal(writes.length, creator === actionsBot ? 0 : 1);
  }
});

test('unrelated incomplete PRs and null issue entries do not hide a valid link', async () => {
  const unrelated = { ...pull(2, []), closingIssuesReferences: null };
  const { run, writes } = fixture([null, unrelated, pull(3, [null])], [pull(1, [null, issue])]);
  await run();
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'success']]);
});

test('incomplete data for the target is an error, not a missing link', async () => {
  const pr = pull(1, []);
  const pages = [
    null, [null], [{ ...pr, headRefOid: null }],
    [{ ...pr, closingIssuesReferences: null }],
    [{ ...pr, closingIssuesReferences: { nodes: null } }],
    [pull(1, [foreign, null])], [pull(1, [{ repository: null }])], [pull(1, [{ ...issue, url: null }])],
  ];
  for (const page of pages) {
    const { run, writes } = fixture(page);
    await assert.rejects(run, /Incomplete issue links|Incomplete pull request page|No open PR/);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'error']]);
  }
});

test('missing commit history disables deduplication without blocking the check', async () => {
  for (const commits of [null, { nodes: null }, { nodes: [null] }, { nodes: [{ commit: null }] }]) {
    const { run, writes } = fixture([{ ...pull(1, [issue]), commits }]);
    await run();
    assert.equal(writes[0].state, 'success');
  }
});

test('incomplete links for a shared SHA block both PRs regardless of page order', async () => {
  const linked = pull(1, [issue]);
  const unknown = { ...pull(2, [null]), headRefOid: linked.headRefOid };
  for (const pages of [[[linked], [unknown]], [[unknown], [linked]]]) {
    const { run, writes } = fixture(...pages);
    await assert.rejects(run, /Incomplete issue links/);
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'error']]);
  }
});

test('two PRs sharing one SHA require links on both, regardless of ordering', async () => {
  const linked = pull(1, [issue]);
  const missing = { ...pull(2, []), headRefOid: linked.headRefOid };
  for (const prs of [[linked, missing], [missing, linked]]) {
    const { run, writes } = fixture(prs);
    await run();
    assert.equal(writes.length, 1);
    assert.equal(writes[0].state, 'failure');
    assert.equal(writes[0].target_url, missing.url);
  }
});

test('a missing link on a shared head invalidates the shared success', async () => {
  const linked = pull(1, [issue], previousSuccess);
  const missing = { ...pull(2, [], previousSuccess), headRefOid: linked.headRefOid };
  for (const prs of [[linked, missing], [missing, linked]]) {
    const { run, writes } = fixture(prs);
    await run();
    assert.deepEqual(writes.map(s => [s.sha, s.state]), [['sha-1', 'pending'], ['sha-1', 'failure']]);
    assert.equal(writes[1].target_url, missing.url);
  }
});

test('a failed status write propagates without writing to another PR', async () => {
  const { run, github } = fixture([pull(1, [issue]), pull(2, [])]);
  const attempts = [];
  github.rest.repos.createCommitStatus = async args => {
    attempts.push(args.sha);
    throw new Error('unavailable');
  };
  await assert.rejects(run, /unavailable/);
  assert.deepEqual(attempts, ['sha-1']);
});

test('if both lookups fail, only the event head receives an error', async () => {
  const { github, context, run, writes } = fixture();
  github.graphql = async () => { throw new Error('lookup failed'); };
  github.rest.pulls.get = async () => { throw new Error('REST unavailable'); };
  context.payload.pull_request.head = { sha: 'event-head' };
  await assert.rejects(run, /lookup failed/);
  assert.deepEqual(writes.map(s => [s.sha, s.state]), [['event-head', 'error']]);
});
