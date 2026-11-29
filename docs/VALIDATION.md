# Validation record — experimental v0.2.3

Current source is 0.2.3. Earlier records below are retained as historical evidence.

## 0.2.3 release gate

The scaffold and packaged-schema changes passed the full discovered suite on Windows/Python 3.12.3: **121 tests run, 120 passed and one existing Windows symlink-permission skip** in 917.287 seconds. The run includes real four-process healthy and intentionally corrupted generated projects, report validation, dependency/process cleanup and the existing numerical oracles. A final focused scaffold/schema run passed **11 tests** after pinning the generated install source to the `v0.2.3` GitHub Release tarball. Documentation validation passed for eight files and twelve local links.

The wheel and sdist built successfully. A clean external target installed the wheel without dependencies, generated exactly three project files, loaded the packaged schema, and rejected an invalid report with `ReportValidationError`. This verifies packaged resources and the offline boundary; it is not a claim that the generated workflow has run on GitHub or that the Release tarball existed before publication.

## 0.2.2 release gate

The process-cleanup implementation passed 109 discovered tests (108 passed, one existing Windows symlink-permission skip), docs validation, Python compilation, workflow YAML/SHA checks and `git diff --check`. Independent scoped re-review addressed the POSIX zombie-only and Windows exit-race findings with no new Critical/Important breakage. Hosted CI and native Linux zombie execution remain external gates.

Recorded 2026-11-19 for the 0.2.1 pre-release. These are actual local execution results,
not a correctness proof, external user study, model-quality evaluation or performance
claim.

## 0.2.1 follow-up — reproducible dependencies and process-tree cleanup

The 0.2.1 local validation environment was Windows with Python 3.12.3, PyTorch
2.12.0+cpu and NumPy 2.4.6. The package declarations remain broad
(`python>=3.10`, `torch>=2.4,<3`, `numpy>=1.24,<3`); `constraints-ci.txt` locks the
combinations exercised by CI:

| CI lane | Python | PyTorch | NumPy |
|---|---:|---:|---:|
| Lower supported dependencies | 3.10.13 | 2.4.0+cpu | 1.24.0 |
| Upper tested dependencies, Linux and Windows | 3.12.3 | 2.12.0+cpu | 2.4.6 |

The lower lane is configured for Linux/Python 3.10.13. The upper lane runs on both
Linux and Windows with Python 3.12.3 so the same dependency pair also exercises the
Windows Job Object
path. These CI lanes are configuration evidence; the historical local result above
is not represented as a completed lower-lane run.

`tests/test_descendant_cleanup.py` starts a real worker that spawns a real sleeping
child and records that child's PID in a test-owned file. Before the fix, the focused
test failed because the direct worker was killed but descendant PID 99436 remained
alive. After the fix, the same test passed: the parent detected and reaped the owned
descendant before returning `INVALID/worker_timeout`.

Cleanup uses a Windows Job Object with kill-on-close for a child created suspended and
assigned before it can run user code. POSIX workers start in a new session/process group,
which the parent signals and verifies after the direct worker exits. If a descendant is
detected but cleanup cannot be verified, the result is `INVALID` with
`cleanup_unverified`; verified cleanup leaves the original verdict unchanged. The
schema-1 report shape and the PASS/DRIFT/INVALID verdict meanings are unchanged, and no
public `evidence` field was added. This is lifecycle cleanup for trusted callbacks, not
a security sandbox or certification of deliberately detached processes.

Follow-up verification on Windows/Python 3.12.3 with the upper dependency pair:

- `PYTHONPATH=src python -B -m unittest tests.test_descendant_cleanup -v`: **2 tests
  passed** in 21.570 s.
- `PYTHONPATH=src python -B -m unittest discover -s tests -v`: **103 tests, 102 passed
  and one skipped** in 998.254 s. The skip is the existing Windows symlink-permission
  case; it is not counted as a pass.
- `python scripts/check_docs.py`: **OK (8 files, 11 local links)**.
- `git diff --check`: passed. The lower dependency lane was not executed locally; its
  exact CPU wheels were resolved successfully with pip dry runs.

## 0.2.1 — RNG format validation

The independent read-only review of 0.2.0a1 reported that a structurally self-consistent
but invalid RNG observation was accepted. The exact counterexample: a Torch state
recorded as dtype float32 with shape `[0]`. Both runs then carried the same invalid value,
so the comparison matched and the audit could pass.

Fix: `src/resumetrace/rng_format.py` derives the expected format from the running
interpreter and the parent checks every observation before comparison:

- Python state: version integer, internal tuple of the declared length with integer
  leaves, Gaussian cache `None` or float;
- NumPy state: key string, MT19937 tensor with the declared dtype and shape (uint32,
  624), position integers and a float Gaussian cache;
- Torch state: declared dtype (uint8) and shape (5056 on this build).

Rejection is `invalid_worker_result`, the same reason used for other malformed worker
evidence; no new public state or CLI flag was added.

- `python -m unittest discover -s tests -v`: **101 tests, 100 passed and one skipped** in
  1060.076 s. The skip is actual symlink creation denied by Windows; no permissions were
  changed to force it. Do not call this 101 passing tests.
- `tests/test_global_rng.py::test_parent_rejects_structurally_invalid_rng_from_real_worker`
  captures a real worker result and mutates five cases: the float32 empty Torch state,
  a wrong Torch shape, a wrong NumPy dtype, a truncated Python state tuple and a
  non-numeric Gaussian cache. All five raise before comparison. The test is built from
  captured evidence, not from hand-written fixtures.
- No change to the demo, report schema, CLI or result states.


Recorded 2026-11-19 for the 0.2.0a1 pre-release, with the earlier v0.1 checks retained below where still relevant. These are actual local execution results, not a correctness proof, external user study, model-quality evaluation or performance claim.

## Local execution

Environment: Windows, Python 3.12.3, PyTorch 2.12.0+cpu, NumPy 2.4.6.

- `python -m unittest discover -s tests -v`: 100 tests, **99 passed and one skipped**. The skip is actual symlink creation denied by Windows; no permissions were changed to force it. Do not call this 100 passing tests.
- The 0.2 suite adds real `TorchSession` wrapper tests: actual model/optimizer parameter-name binding, SGD/AdamW state, native gradients, module modes and `requires_grad`, all three gradient policies, callback mutation guards, save-purity evidence, alias/storage-overlap rejection, unsupported optimizer/state rejection, and protocol declarations across workers. The guarded example is executed through the public `audit_resume` entry point.
- The earlier 0.1.0 run had 63 tests with 62 passed and one skipped; it remains a historical baseline, not evidence for the new adapter.
- `PYTHONPATH=src python scripts/verify_examples.py --out <new-directory>`: eight recorded cases accepted. Complete checkpoints passed at three configurations; missing optimizer/RNG/cursor/scheduler and process-local-cache cases produced DRIFT with valid controls. The script binds its own SHA-256 and runtime source-file hashes to the output.
- Installation check: the built wheel was installed into a newly created venv, invoked outside the source directory with isolated import mode. Normal demo returned 0/PASS; process-cache returned 1/DRIFT. PyTorch and NumPy were reused from the existing environment, so this is **not a clean dependency installation claim**.
- Public [example manifest](example-manifest.json) binds the two published recorded reports to their JSON/HTML bytes and runtime source identities. The examples use synthetic data and a tiny original model.

The configured CI matrix runs fresh package installation and tests on Linux Python 3.10/3.12 and Windows Python 3.12. Consult the repository's actual checks for the current outcome; local results do not substitute for cloud results or every dependency-version combination.

## Checks that distinguish real failures

- The module-cache example has a same-process passing control and a cold-process mismatch. No cached input batch list is fed to both runs.
- Each omitted global RNG is detected even when every reported loss is identical. Complete RNG restoration passes. All three RNG domains contribute to the same observation budgets.
- A scheduler checkpoint can have identical continuation losses at an aligned boundary but different state; the paired unaligned-boundary example also changes losses.
- Independent `struct`-encoded expected bytes verify float32/64/16, bfloat16, a lazy complex conjugate, and uint64 tensor hashes. Exact signed zero is distinguished.
- A disposable source-copy mutation changes the comparison predicate to always-equal. The named equal-norm/different-value test then fails its actual assertion; an import error is not accepted as detection. The live source is unchanged.
- Worker failure, incomplete protocol output, nonfinite/unsupported state, budgets, observation RNG consumption and timeout are exercised separately from valid checkpoint drift.

## Bugs found during verification

1. Initial worker observations checked observer RNG purity but did not include global RNG in state evidence. A real cold-process counterexample incorrectly passed. The wrapper now includes Python, NumPy and CPU PyTorch RNG evidence, and the parent rejects missing domains.
2. Windows virtual-environment redirectors produced a runtime PID different from the Popen PID. Actual installed-package execution failed. A direct base-interpreter launch with CPython's child-only venv context preserves both the package environment and strict PID identity. A fresh venv regression now passes.
3. Constant large losses caused division by zero in the SVG chart; opposite finite extremes overflowed. Normalization now happens before subtraction, with finite-coordinate regression cases.
4. Matching non-loss metrics were absent from HTML. Every comparison now has inspectable metrics/evidence. Empty-checkpoint INVALID results and hashed filename identifiers also render correctly.
5. Initial sdist omitted fixtures, integration examples and the Chinese guide. The manifest now includes the reproducible source files, while excluding local planning/coordination artifacts.

## Browser and file boundary

Actual installed-package reports were opened in Chromium at 1200 px and an emulated 390 px. No horizontal page overflow was observed; reports contained zero scripts and zero external resource requests. The mobile SVG labels were measured and increased from about 5.8 effective px to about 11.6 px. This is limited browser review, not a complete assistive-technology audit or a claim about every browser.

HTML user strings are escaped. Output overwrite, same-destination refusal, strict finite JSON and atomic per-file publication have executable tests. JSON/HTML publication is not a transaction across both files.

## Review limitations

The v0.1 demo/report/CLI received a separate scoped review. Its two must-fix findings were reproduced, repaired and separately re-reviewed, along with schema and input-boundary fixes. Core implementation was inspected by the main development session, which independently reproduced the RNG and installed-venv failures.

The 0.2.0a1 `TorchSession` observer was implemented and verified in the main session through the tests described above. It has **not** received a separate independent code review, and a new whole-project final reviewer was still unavailable. **There is no independent final whole-project approval.** Passing tests are not presented as a substitute for that missing review. The release remains explicitly experimental.

No external users, GPU/distributed/AMP training, arbitrary loader workers, cross-platform bitwise equivalence, non-RNG observer purity, or arbitrary save-callback side effects have been certified. The observer supports only a trusted CPU `torch.nn.Module` and the native `torch.optim.SGD`/`torch.optim.AdamW` classes reachable as ordinary instance attributes; it is not automatic discovery for arbitrary training frameworks, optimizers or model wrappers. The generic interface still requires users to expose relevant state, and save purity covers Torch RNG state, not every global side effect.
