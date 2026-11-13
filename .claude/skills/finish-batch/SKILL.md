---
name: finish-batch
description: Close out a batch of engine work that is implemented and approved - remove the comments it made outdated, record what was noticed in Known gaps, and leave the tree ready to commit without committing.
disable-model-invocation: true
---

# Finish a batch

The user runs this once a batch of engine work is implemented, its checks have passed and they agree with
the end-of-batch summary. Running it is their OK for every step below, for this batch only. Work from that
summary (the outdated comments it listed, what it noticed but didn't change). If there is no such summary in the
conversation, or one of these steps is unclear, ask instead of guessing.

1. **Remove the outdated comments.** Only the TODOs, docstring entries and commented-out lines the summary
   listed as outdated by this batch (a "not implemented yet" list naming its moves, a commented list of moves now
   in code). Delete only the outdated part of a line. Never touch parked blocks or other TODOs.
2. **Known gaps in `KNOWN_GAPS.md`.**
   - Add every "noticed but not changed" item from the summary that the user didn't decline, under the area
     heading it belongs to and next to the gaps it goes with, in the file's style: short, sources tagged
     `[pp]` / `[SD]`.
   - Remove the entries, or the parts of them, that the batch resolved.
3. **Checks.** If step 1 changed code, run `pytest`. If an `@njit` function changed beyond its docstring, also run
   `pytest -m jit`. Report any failure and stop there.
4. **Ready to commit.** Don't stage or commit. Show `git status --short` and `git diff --stat`, then propose a
   commit message in the repo's style: a short title naming the batch, like the recent `git log` subjects ("Recharge
   moves"), followed by the attribution line from the session's instructions.
5. **Report back.** List each comment removed (`file:line`, what it said), each Known gaps line added or
   removed, the check results, and the proposed commit message.
