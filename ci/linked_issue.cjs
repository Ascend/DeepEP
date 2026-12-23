// Copyright (c) 2026, Lu Lu
const timers = require('node:timers/promises');
const CHECK = 'DeepEP / Linked Issue';
const RETRY_DELAYS_MS = [1000, 2000];
const CONTRACT = '.github/workflows/ci-contract.yml';

// Check the upstream branch, never the PR's proposed workflow or the runner's checkout.
async function hasContract(github, repo, branch) {
  if (!branch) throw new Error('Missing PR base branch');
  const ref = `refs/heads/${branch}`;
  const { repository } = await retryTransient(() => github.graphql(`
    query BranchCI($owner: String!, $repo: String!, $ref: String!, $path: String!) {
      repository(owner: $owner, name: $repo) {
        ref(qualifiedName: $ref) { name }
        contract: object(expression: $path) { __typename }
      }
    }`, { ...repo, ref, path: `${ref}:${CONTRACT}` }));
  // A missing branch also gives a null object. Only skip a confirmed missing file.
  if (repository?.ref?.name !== branch || (repository.contract !== null && !repository.contract?.__typename)) {
    throw new Error(`Cannot verify ${CONTRACT} on ${branch}`);
  }
  return repository.contract?.__typename === 'Blob';
}

// GitHub includes both closing keywords in the PR description and manual sidebar links.
const query = `
  query LinkedIssues($owner: String!, $repo: String!, $after: String, $check: String!) {
    repository(owner: $owner, name: $repo) {
      id
      pullRequests(first: 50, after: $after, states: OPEN) {
        pageInfo { hasNextPage endCursor }
        nodes {
          number
          url
          baseRefName
          headRefOid
          closingIssuesReferences(first: 100) {
            nodes { url repository { id } }
          }
          commits(last: 1) {
            nodes { commit { status { context(name: $check) { state targetUrl creator { __typename login } } } } }
          }
        }
      }
    }
  }`;

async function findHead(github, repo, number, base) {
  const heads = new Map();
  let selected;
  let after = null;
  do {
    const { repository } = await github.graphql(query, { ...repo, after, check: CHECK });
    const { nodes, pageInfo } = repository.pullRequests;
    if (!repository.id || !nodes) throw new Error('Incomplete pull request page');
    for (const pr of nodes) {
      if (!pr?.headRefOid) continue;
      if (pr.number === number && pr.baseRefName === base) selected = pr.headRefOid;
      const links = pr.closingIssuesReferences?.nodes;
      const issue = links?.find(i => i?.url && i.repository?.id === repository.id);
      const incomplete = !issue && (!links || links.some(i => !i?.url || !i.repository?.id));
      if (!heads.has(pr.headRefOid)) heads.set(pr.headRefOid, []);
      heads.get(pr.headRefOid).push({ pr, issue, incomplete });
    }
    after = pageInfo.hasNextPage ? pageInfo.endCursor : null;
  } while (after);
  if (!selected) throw new Error(`No open PR #${number} targeting ${base}`);

  // A status is shared by SHA. Only other PRs at this SHA with CI can block it.
  const enabled = new Map([[base, true]]);
  let result;
  for (const entry of heads.get(selected)) {
    const branch = entry.pr.baseRefName;
    if (!enabled.has(branch)) enabled.set(branch, await hasContract(github, repo, branch));
    if (!enabled.get(branch)) continue;
    if (entry.incomplete) throw new Error(`Incomplete issue links for commit ${selected}`);
    if (!result || !entry.issue) result = entry;
  }
  return result;
}

async function isStaleEvent(github, repo, requested, core) {
  try {
    const { data } = await github.rest.pulls.get({ ...repo, pull_number: requested.number });
    if (data.number !== requested.number) return false;
    return data.state === 'closed' || (data.base?.ref && data.base.ref !== requested.base?.ref) ||
      (data.head?.sha && data.head.sha !== requested.head.sha);
  } catch (error) {
    // If both lookups fail, keep reporting the error on the original event's commit.
    core.info(`Could not refresh PR #${requested.number}: ${error.message}`);
    return false;
  }
}

async function canRecheckFromComment({ github, context, core }) {
  const { action, issue, comment } = context.payload;
  if (action !== 'created' || !issue?.pull_request || issue.state !== 'open' ||
      comment?.body?.trim() !== '/check-issue') return false;

  // Reruns must check the original comment author.
  const username = comment.user?.login;
  if (!username) return false;
  const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ ...context.repo, username });
  if (data.permission === 'write' || data.permission === 'admin') return true;
  core.info('Skipping /check-issue because the comment author needs repository write access.');
  return false;
}

async function retryTransient(request) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await request();
    } catch (error) {
      const transient = error.status ? [408, 500, 502, 503, 504].includes(error.status)
        : ['ECONNRESET', 'ETIMEDOUT', 'EAI_AGAIN'].includes(error.code ?? error.cause?.code);
      if (!transient || attempt >= RETRY_DELAYS_MS.length) throw error;
      await timers.setTimeout(RETRY_DELAYS_MS[attempt]);
    }
  }
}

function writeStatus(github, repo, status) {
  const args = { ...repo, context: CHECK, ...status };
  return retryTransient(() => github.rest.repos.createCommitStatus(args));
}

function markPending(github, repo, sha) {
  return writeStatus(github, repo, { sha, state: 'pending', description: 'Rechecking the issue link' });
}

async function checkLinkedIssues({ github, context, core }) {
  const { repo, payload, eventName } = context;
  const manual = eventName === 'issue_comment' || eventName === 'workflow_dispatch';
  const eventPR = eventName === 'issue_comment' ? payload.issue : payload.pull_request;
  const number = Number(eventName === 'workflow_dispatch' ? payload.inputs?.pr_number : eventPR?.number);
  if (!Number.isSafeInteger(number) || number < 1) throw new Error('Invalid PR number');

  // A manual run starts on the default branch. Resolve the requested PR first.
  let requested = payload.pull_request;
  if (manual) {
    const { data } = await retryTransient(() => github.rest.pulls.get({ ...repo, pull_number: number }));
    if (eventName === 'issue_comment' && data.number === number && data.state === 'closed') {
      core.info(`Skipping /check-issue for closed PR #${number}.`);
      return;
    }
    if (data.number !== number || data.state !== 'open' || !data.base?.ref || !data.head?.sha) {
      throw new Error(`Expected an open PR #${number} with a base branch and head commit`);
    }
    requested = data;
  }

  let head;
  try {
    const base = requested.base?.ref;
    if (!await hasContract(github, repo, base)) {
      core.info(`Skipping PR #${number}: ${base} has no ${CONTRACT}.`);
      return;
    }
    // Invalidate any previous success before checking a manual sidebar change.
    if (manual) await markPending(github, repo, requested.head.sha);
    head = await findHead(github, repo, number, base);
    if (manual && head.pr.headRefOid !== requested.head.sha) {
      throw new Error(`PR #${number} head changed during the check. Retry DeepEP Linked Issue.`);
    }
  } catch (error) {
    if (requested?.state === 'open') {
      // A manual check must finish the pending status on its original commit.
      if (!manual && await isStaleEvent(github, repo, requested, core)) {
        core.info(`Skipping stale event for PR #${number} at ${requested.head.sha}`);
        return;
      }
      await writeStatus(github, repo, {
        sha: requested.head.sha, state: 'error',
        description: 'Could not verify the issue link. Retry DeepEP Linked Issue.',
      });
    }
    throw error;
  }

  const { pr, issue } = head;
  const state = issue ? 'success' : 'failure';
  const target = issue ? issue.url : pr.url;
  const previous = pr.commits?.nodes?.[0]?.commit?.status?.context;
  core.info(`PR #${pr.number}: ${state} (${target})`);
  // Always finish a manual check, even if GraphQL still shows the status before pending.
  if (!manual && previous?.creator?.__typename === 'Bot' && previous.creator.login === 'github-actions' &&
      previous.state === state.toUpperCase() && previous.targetUrl === target) return;

  // Removing the last link can invalidate a success without changing the commit.
  if (!manual && !issue && previous?.state === 'SUCCESS') {
    try {
      await markPending(github, repo, pr.headRefOid);
    } catch (error) {
      core.warning(`Could not mark ${pr.headRefOid} pending. Publishing failure directly. ${error.message}`);
    }
  }

  const hint = pr.baseRefName === payload.repository?.default_branch
    ? 'add Closes #<number> to the description or link a repository issue in Development.'
    : 'link a repository issue in Development.';
  const description = issue ? 'Linked to an issue in this repository' : `PR #${pr.number}: ${hint}`;
  await writeStatus(github, repo, { sha: pr.headRefOid, state, description, target_url: target });
}

module.exports = { canRecheckFromComment, checkLinkedIssues };
