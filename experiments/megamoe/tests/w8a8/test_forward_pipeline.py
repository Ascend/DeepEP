"""CPU invariants for the dense EP32 forward schedule, without device dependencies."""

import itertools
import random
import unittest


def groups(counts):
    return [(e, start, min(256, n - start)) for e, n in enumerate(counts)
            for start in range(0, n, 256)]


def turns(n, ready_steps, budget):
    """Model the sliding sentAhead mask. The last turn is a blocking drain."""
    head = mask = 0
    sequence = []
    for step in range(5):
        blocking = step == 4
        distance = sent = 0
        while head + distance < n:
            idx = head + distance
            done = bool(mask & (1 << distance))
            miss = not done and not blocking and ready_steps[idx] > step
            if not done and not miss:
                sequence.append((idx, step))
                mask |= 1 << distance
                sent += 1
            if not distance and not miss:
                head += 1
                mask >>= 1
            else:
                distance += 1
                if distance == 3:
                    break
            if not blocking and sent == budget:
                break
        if head == n:
            break
    return sequence, mask


class ForwardPipeline(unittest.TestCase):
    def test_tail_wave_and_reordering(self):
        rng = random.Random(3)
        for _ in range(160):
            counts = [rng.choice([0, 1, 128, 255, 256, 257, rng.randrange(6000)]) for _ in range(16)]
            rows = groups(counts)
            work, produced, consumed = [], [], []
            while len(produced) < len(rows):
                width = 3 if len(rows) - len(produced) <= 6 else 6
                current = rows[len(produced):len(produced) + width]
                if work and rng.getrandbits(1):
                    consumed.extend(work.pop())
                produced.extend(current)
                if work:
                    consumed.extend(work.pop())
                work.append(current)
                self.assertEqual(consumed, produced[:len(consumed)])
            for pending in work:
                consumed.extend(pending)
            self.assertEqual(consumed, rows)
            self.assertEqual(sum(n for _, _, n in consumed), sum(counts))
            self.assertTrue(all(r % 256 == 0 and 1 <= n <= 256 for _, r, n in rows))

    def test_guest_fix_pair(self):
        for visible, needed, activation, last, dense in itertools.product(
                range(15), range(1, 15), (False, True), (False, True), (False, True)):
            batch = dense and not last and visible >= needed and activation
            if batch:
                self.assertTrue(dense and activation)
                self.assertFalse(last or needed > visible)
            else:
                self.assertTrue(last or not dense or not activation or needed > visible)

    def test_lookahead_and_drain(self):
        for n in range(7):
            for delays in itertools.product(range(5), repeat=n):
                for budget in (2, 3):
                    sequence, mask = turns(n, delays, budget)
                    self.assertEqual(mask, 0)
                    self.assertEqual(sorted(i for i, _ in sequence), list(range(n)))
                    self.assertTrue(all(delays[i] <= step for i, step in sequence))
                    self.assertTrue(all(sum(s == t for _, s in sequence) <= budget for t in range(4)))
        self.assertEqual(turns(6, [4, 0, 0, 0, 0, 0], 3)[0][:2], [(1, 0), (2, 0)])
        self.assertEqual(4 * 6 * (256 // 32) + 24, 216)

    def test_progressive_receipts(self):
        rng = random.Random(13)
        for epoch in (1, 2, (1 << 30), 1):
            complete = set()
            for group in range(16):
                for lane in range(64):
                    first = 256 * group + lane * 4
                    self.assertEqual(bool(first & 4), bool(lane % 2))
                    receipts = [0] * 32
                    order = list(range(32))
                    rng.shuffle(order)
                    # Delayed PUTs and incomplete shared columns cannot release a group.
                    for i in order[:-1]:
                        receipts[i] = epoch
                    self.assertFalse(all(r == epoch for r in receipts))
                    receipts[order[-1]] = epoch
                    columns = rng.randrange(13, 15)
                    early = not lane % 2 and columns == 14 and all(r == epoch for r in receipts)
                    for final in (False, True):
                        if early == final:
                            continue
                        for token in range(first, first + 4):
                            self.assertNotIn(token, complete)
                            complete.add(token)
            self.assertEqual(complete, set(range(4096)))

    def test_sender_cutoff_preserves_final_fold(self):
        # Timeline ticks represent group checks across repeated scans. A
        # late sender observation can only shift work into the early pass.
        rng = random.Random(27)
        for ready in ([0] * 16, [999] * 16, list(range(16, 32)),
                      *([rng.randrange(49) for _ in range(16)] for _ in range(20))):
            for done, lag in itertools.product(range(49), (0, 1, 7)):
                visible = done + lag
                for cutoff in (False, True):
                    early = []
                    for t in range(64):
                        g = t % 16
                        if g not in early and ready[g] <= t:
                            if cutoff and t >= visible:
                                break
                            early.append(g)
                        if g == 15 and (len(early) == 16 or t >= visible):
                            break
                    stop = visible if cutoff else (visible // 16 + 1) * 16
                    self.assertEqual(early, list(dict.fromkeys(
                        t % 16 for t in range(stop) if ready[t % 16] <= t)))
                    mask = sum(1 << g for g in early)
                    final = [g for g in range(16) if not mask & (1 << g)]
                    self.assertEqual(sorted(early + final), list(range(16)))

    def test_shared_prefix_and_suffix(self):
        for gap_mask in (0, (1 << 32) - 1, 0xAA93AA17):
            jobs = []
            for worker in range(32):
                first = worker // 2 * 14 + worker % 2 * 7
                prefix = 2 if (gap_mask >> worker) & 1 else 0
                jobs.extend(range(first, first + prefix))
                jobs.extend(range(first + prefix, first + 7))
            self.assertEqual(sorted(jobs), list(range(16 * 14)))


if __name__ == "__main__":
    unittest.main()
