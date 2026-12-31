# _SOURCES_raw.md — hexa-ntk (Staging 2026-06-04)

> **Pfad-Entschaerfung 2026-08-26.** Die Quelle-Spalte trug vollstaendige lokale Pfade
> des Arbeitsrechners (Benutzername, Cloud-Ordner). Vor einem Sichtbarkeits-Wechsel
> ist das eine unnoetige Preisgabe ohne Nutzen fuer die Nachvollziehbarkeit; die
> maschinen-spezifischen Praefixe sind durch Platzhalter ersetzt
> (`<staging-drive>` 17x, `<staging-lokal>` 2x). Laufwerksbuchstabe, Projektordner
> und Dateiname bleiben stehen. Die SHA-256-Praefixe sind unveraendert;
> `python scripts/verify_sources.py` deckt weiterhin 17/17 Eintraege (exit 0).
> Achtung: die alten Pfade bleiben in der Git-Historie.


| SHA256 (16) | mtime | Ziel | Quelle |
|---|---|---|---|
| A4B6EF52247ED5AA | 2026-05-25 14:33 | src | C:\<staging-lokal>\coworker-dde\src\hexantk_v3.py |
| 234106F54BFF22FD | 2026-04-06 22:50 | spec | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\HexaNTK_Review_Gehaertet.md |
| 4A97524E450E91CD | 2026-05-26 14:05 | results | C:\<staging-lokal>\coworker-dde\evidence\2026-05-26_gate-run\logs\hexantk_v3.log |

## src/toolkit/ — 16 Module (append-only, ergaenzt 2026-06-19)

> **Schema.** `SHA256 (16)` = `sha256(<repo-Datei>)[:16].upper()` (gleiche Konvention wie oben,
> nicht die Quell-Datei). `mtime` = mtime der **Quell-Datei** (0Archiv-Snapshot, READ-ONLY).
> `Quelle` = Herkunft; "(in-repo modifiziert, Commit X)" markiert Module, deren aktuelle Bytes vom
> 04-06-Snapshot **abweichen**, weil sie nach der Uebernahme im Repo gehaertet wurden (Lint-Baseline
> Commit `0865915`, Atomic-Checkpoint-Fix `c6628d8`, Durability-Praezisierung `5b88d29`) —
> Provenance = Original-Quelle + abgeleitete Form (SLSA-Praxis: beide festhalten). Re-verifizierbar
> mit `python scripts/verify_sources.py` (rechnet die SHA-256 der Repo-Dateien gegen diese Tabelle).
> Die 8 NICHT als "in-repo modifiziert" markierten Module sind byte-identisch zum 04-06-Snapshot.

| 7D48D5B659D08A05 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\benchmark_hex_v3.py (in-repo modifiziert, Commit 0865915) |
| 2BBFD0218DEBBF0F | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\checkpoint_integration_hex_v3.py (in-repo modifiziert, Commit 5b88d29) |
| A8ACCD446EC287D6 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\dataloader_utils_hex_v3.py (in-repo modifiziert, Commit 0865915) |
| DF201FDE60688DAF | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\dataset_split_hex_v3.py |
| 72019F9045DF105D | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\ema_hex_v3.py |
| 4C0BC9B6D6233180 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\failure_signature_hex_v3.py |
| D0192688CE5222F1 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\operator_adapter_hex_v3.py |
| BB8B7E456C1B7DEB | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\resume_utils_hex_v3.py |
| 8B1886090583A412 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\runner_hex_v3.py (in-repo modifiziert, Commit 0865915) |
| DE5B1FE6EA89314D | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\test_benchmark_hex_v3.py (in-repo modifiziert, Commit 0865915) |
| E18BF23374494EE9 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\test_checkpoint_integration_hex_v3.py (in-repo modifiziert, Commit c6628d8) |
| 54FE8C5313B45824 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\test_dataloader_utils_hex_v3.py |
| 574B8851CE411016 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\test_ema_hex_v3.py |
| C0EAD8D722BCE4D4 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\test_operator_adapter_hex_v3.py (in-repo modifiziert, Commit 0865915) |
| AB14B563E7D9EA9C | 2026-07-03 00:00 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\test_runner_hex_v3.py (in-repo modifiziert: HexTrainingRunner-Coverage-Tests 25%->79%, vero/hexa-ntk-coverage-ratchet-runner) |
| 1FAB88FF9CCA6627 | 2026-04-06 22:50 | src/toolkit | G:\<staging-drive>\0Archiv Snapshots\Hex-HexaNTK\3HexaNTK\warmstart_utils_hex_v3.py |

## src/toolkit/ — Ergaenzung 2026-07-03 (append-only)

> Neues Testfile, **in-repo erstellt** (kein 0Archiv-Snapshot als Quelle): schliesst die
> Coverage-Luecke von `dataset_split_hex_v3.py` (vorher 0% — einziges Modul ohne Tests).
> `mtime` = Erstellzeit im Repo.

| 8890E69A5CC1AA6B | 2026-07-03 03:51 | src/toolkit | in-repo erstellt, Branch claude/code-analysis-optimization-ajgyce: test_dataset_split_hex_v3.py |

## src/toolkit/ — Derived forms 2026-09-23 (append-only, PR #31)

> Imported-original locators above remain immutable. These rows record the
> current derived bytes for the explicit resume_from path fix and its tests.

| B8BE0568BB7AF782 | 2026-09-23 00:00 | src/toolkit | in-repo derived, PR #31 explicit resume path: checkpoint_integration_hex_v3.py |
| 0A917FA7C56F2222 | 2026-09-23 00:00 | src/toolkit | in-repo derived, PR #31 explicit resume path + fail-closed missing resume_from: runner_hex_v3.py |
| 00AC58F5C9B3E19F | 2026-09-23 00:00 | src/toolkit | in-repo derived, PR #31 regression tests: test_checkpoint_integration_hex_v3.py |
| 385A6A2DC36E4AC9 | 2026-09-23 00:00 | src/toolkit | in-repo derived, PR #31 regression tests (+ own-checkpoint-present case, F31-1; missing resume_from fails closed): test_runner_hex_v3.py |
## src/toolkit/ — Derived forms 2026-09-23 (append-only, PR #30)

> The imported-original rows above remain immutable. These additional rows pin
> the current in-repo derived bytes for the H1/benchmark hardening; the final
> SHA values are filled from the fail-closed provenance gate.

| 97339519C3A96F28 | 2026-09-23 00:00 | src/toolkit | in-repo derived, PR #30 H1/benchmark hardening (+ float32 accumulation, per-step H1 loop, single validation): benchmark_hex_v3.py |
| 2466DB271C4DAE8D | 2026-09-23 00:00 | src/toolkit | in-repo derived, PR #30 regression tests (+ exact-gradient H1 oracle, F30-1; fp16/memory/validation, round 2): test_benchmark_hex_v3.py |

## src/toolkit/ — H1 error-only path 2026-09-24 (append-only, PR #30)

> The unnormalised H1 RMSE path no longer computes the target gradient that
> only the normalised metric needs. The regression binds one stencil call per
> rollout step while H1 nRMSE keeps both error and target terms.

| 0392725750BAF4D9 | 2026-09-24 00:00 | src/toolkit | in-repo derived, PR #30 error-only H1 path: benchmark_hex_v3.py |
| B6B1E9916FD640A4 | 2026-09-24 00:00 | src/toolkit | in-repo derived, PR #30 error-only H1 regression: test_benchmark_hex_v3.py |
## src/toolkit/ — Ergaenzung 2026-09-23 (append-only)

> Neue Stress-/Shift-Vertragsdateien, in-repo erstellt. Die SHA-Pins werden vom
> fail-closed Provenance-Gate gegen die aktuellen Repo-Bytes verifiziert.

| 7074616F72C9870D | 2026-09-23 00:21 | src/toolkit | in-repo erstellt, PR #32: stress_hex_v3.py |
| 736E7595EDAAF3AC | 2026-09-23 00:21 | src/toolkit | in-repo erstellt, PR #32: test_stress_hex_v3.py |

## src/toolkit/ — Review-hardening derived forms 2026-09-23 (append-only, PR #32)

> The original PR #32 creation rows above are retained as lineage. These rows
> pin the post-review immutable/self-consistent stress evidence implementation.

| 34C92C112A40BE46 | 2026-09-23 00:49 | src/toolkit | in-repo derived, PR #32 review-hardening: stress_hex_v3.py |
| 75AEA74A3CF101F0 | 2026-09-23 00:49 | src/toolkit | in-repo derived, PR #32 review-hardening tests: test_stress_hex_v3.py |

## spec/ + src/toolkit/ — Second-review hardening 2026-09-23 (append-only, PR #32)

> The authoritative stress contract itself is now SHA-indexed. Prior toolkit
> rows remain as lineage; the following rows pin the current underflow-hardened
> implementation and tests.

| A9EB2FEE22AB4A97 | 2026-09-23 01:00 | spec | in-repo created/updated, PR #32: STRESS_SHIFT_CONTRACT_v1.md |
| 34876C4B56EFACA1 | 2026-09-23 01:00 | src/toolkit | in-repo derived, PR #32 underflow hardening: stress_hex_v3.py |
| 4A0685F445D0A679 | 2026-09-23 01:00 | src/toolkit | in-repo derived, PR #32 underflow regression tests: test_stress_hex_v3.py |

## spec/ + src/toolkit/ — Third-review hardening 2026-09-23 (append-only, PR #32)

> Equalita F32-1/F32-2: direction-preserving degradation floor
> (`max(E_s, eps) / max(E_0, eps)` + `degradation_floored`) and the spec/ target
> in `scripts/verify_sources.py` (the spec pin is now gate-checked). Prior rows
> remain as lineage; the gate reads the last row per file name.

| 95100B4D8B668153 | 2026-09-23 10:49 | spec | in-repo updated, PR #32 direction-preserving floor: STRESS_SHIFT_CONTRACT_v1.md |
| 23EA1FBDA46C5E5A | 2026-09-23 10:47 | src/toolkit | in-repo derived, PR #32 direction-preserving floor: stress_hex_v3.py |
| 4FE5220068122DCE | 2026-09-23 10:56 | src/toolkit | in-repo derived, PR #32 floor/underflow regression tests: test_stress_hex_v3.py |
| C4E4199FE420E0D6 | 2026-09-23 10:51 | src/toolkit | in-repo erstellt, PR #32 spec-target gate tests: test_verify_sources_gate.py |

## src/toolkit/ — Gate covers every file type 2026-09-23 (append-only, PR #32, E7)

> scripts/verify_sources.py now enumerates all files under src/toolkit/ and spec/
> (git ls-files, any extension); the gate tests below probe type, case,
> sub-directory and symlink. Prior rows remain as lineage.

| 84B550E7AECC05BC | 2026-09-23 12:17 | src/toolkit | in-repo derived, PR #32 E7 all-file-type gate tests: test_verify_sources_gate.py |

## src/toolkit/ — Git-mode exclusion regression 2026-09-24 (append-only, PR #32)

> The documented __pycache__/ exception is now enforced in Git mode too;
> a tracked cache artifact does not become a provenance source merely because
> it is present in the index.

| 0C8B6BD519D34E81 | 2026-09-24 00:00 | src/toolkit | in-repo derived, PR #32 tracked-pycache regression: test_verify_sources_gate.py |

## src/toolkit/ — Final-review fail-closed hardening 2026-09-24 (append-only, PR #32)

> Final re-review hardening: filesystem target-root symlinks, traversal errors
> and broken Git metadata no longer downgrade to a passing archive scan; exact
> Real values are sign-checked before binary64 conversion and nonzero values
> that underflow to zero are refused. Prior rows remain lineage.

| 0E7E5F55A8F6DEC9 | 2026-09-24 00:15 | src/toolkit | in-repo derived, PR #32 exact-Real numeric boundary: stress_hex_v3.py |
| A76CB45A01242259 | 2026-09-24 00:15 | src/toolkit | in-repo derived, PR #32 exact-Real regressions: test_stress_hex_v3.py |
| 8051560D9B84B2F8 | 2026-09-24 00:15 | src/toolkit | in-repo derived, PR #32 archive/git traversal regressions: test_verify_sources_gate.py |

## src/toolkit/ — binary64 overflow contract 2026-09-25 (append-only, follow-up to PR #32)

> Exact Reals beyond binary64 range (Fraction(10**400), 10**400) made float()
> raise OverflowError instead of the contract ValueError; the conversion in
> _finite_nonnegative and in metadata normalization now re-raises it as
> ValueError (from exc). Prior rows remain lineage.

| 0B0A80BFDC117DC1 | 2026-09-25 11:22 | src/toolkit | in-repo derived, PR #32 follow-up binary64 overflow contract: stress_hex_v3.py |
| A02425898B8A21BC | 2026-09-25 11:22 | src/toolkit | in-repo derived, PR #32 follow-up overflow regressions: test_stress_hex_v3.py |

## src/toolkit/ — binary64 overflow contract, sibling validators 2026-09-25 (append-only, PR #35 E2)

> Same class in benchmark_hex_v3 (_coerce_real_scalar, _validate_nonnegative_finite;
> _validate_positive_finite via _coerce_real_scalar) and dataset_split_hex_v3
> (_extract_dt_value, int dt): OverflowError from float() is re-raised as
> ValueError (from exc), keeping each module's existing wording where one exists.
> Prior rows remain lineage.

| 929022D78BCA8E15 | 2026-09-25 11:51 | src/toolkit | in-repo derived, PR #35 E2 binary64 overflow contract: benchmark_hex_v3.py |
| 4C18ACC89FDB92A9 | 2026-09-25 11:51 | src/toolkit | in-repo derived, PR #35 E2 overflow regressions: test_benchmark_hex_v3.py |
| 51FBAC90CF50961F | 2026-09-25 11:51 | src/toolkit | in-repo derived, PR #35 E2 dt binary64 overflow: dataset_split_hex_v3.py |
| 331CA34CF4FEA7E8 | 2026-09-25 11:51 | src/toolkit | in-repo derived, PR #35 E2 dt overflow regressions: test_dataset_split_hex_v3.py |

## src/toolkit/ — metadata overflow cause assert 2026-09-25 (append-only, PR #35 P3-2)

> Review finding P3-2: the `from exc` chain in the stress metadata path was
> untested (mutant `from None` stayed green). Test-only change; prior rows
> remain lineage.

| EE8D734CA0F9567A | 2026-09-25 12:22 | src/toolkit | in-repo derived, PR #35 P3-2 metadata cause assert: test_stress_hex_v3.py |

## src/toolkit/ — trajectory_id and best-metric contracts 2026-09-25 (append-only, issues #36 #37)

> #36: int(trajectory_id) raised a raw OverflowError for inf and silently
> truncated non-integral reals (1.5 -> group 1); _extract_trajectory_id now
> raises the contract ValueError (from exc) and keeps every exact integer key.
> #37: save_best_model_checkpoint validated the metric after changing state and
> promoted NaN as best; the metric is now checked first (NaN/inf/10**400 ->
> ValueError), best_metric_value is committed only after the write succeeds,
> and the runner skips a NaN/inf validation metric with a FailureSignature
> (kind NaN_or_Inf_Metric, documented in failure_signature). Prior rows remain
> lineage.

| F30EF2CE260AA5E1 | 2026-09-25 22:26 | src/toolkit | in-repo derived, #36 trajectory_id finite-integer contract: dataset_split_hex_v3.py |
| 8292860F737550D6 | 2026-09-25 22:26 | src/toolkit | in-repo derived, #36 trajectory_id regressions: test_dataset_split_hex_v3.py |
| CB266B033EDD716A | 2026-09-25 22:26 | src/toolkit | in-repo derived, #37 validate-write-commit best metric: checkpoint_integration_hex_v3.py |
| 133BD71D42FCAEB3 | 2026-09-25 22:26 | src/toolkit | in-repo derived, #37 best-metric regressions: test_checkpoint_integration_hex_v3.py |
| BC73D943B9725297 | 2026-09-25 22:26 | src/toolkit | in-repo derived, #37 non-finite validation metric skip: runner_hex_v3.py |
| 9D4C04AE428D1952 | 2026-09-25 22:26 | src/toolkit | in-repo derived, #37 runner regressions: test_runner_hex_v3.py |
| 6D2F401A0C197440 | 2026-09-25 22:26 | src/toolkit | in-repo derived, #37 NaN_or_Inf_Metric kind documented: failure_signature_hex_v3.py |

## src/toolkit/ — dt finiteness contract 2026-09-26 (append-only, issue #39)

> #39: with group_by_dt=True a non-finite dt became part of the group key;
> nan != nan, so every sample with a fresh nan formed its own group and one
> trajectory could land in both train and val (reproduced 50/50 seeds).
> _extract_dt_value now raises the contract ValueError for nan/inf/-inf
> (float incl. numpy float64, scalar tensor) before the key is grouped; dt is
> still read only under group_by_dt. Prior rows remain lineage.

| 626F935200206F98 | 2026-09-26 11:23 | src/toolkit | in-repo derived, #39 dt finiteness contract: dataset_split_hex_v3.py |
| 8860CF78DF346255 | 2026-09-26 11:23 | src/toolkit | in-repo derived, #39 non-finite dt regressions + leakage invariant: test_dataset_split_hex_v3.py |

## spec/ + src/toolkit/ — Post-merge review follow-up 2026-09-27 (append-only, PR #45)

> Codex review threads on PR #45 (open after merge): the spec now carries the
> positivity/DMP contract h^2/(4 D_v) next to the L2 bound (section 5.2a), and
> new regression tests pin the overflow-safe, toward-zero timestep bounds and
> the README source anchors. Prior rows remain lineage.

| FA25DE9F8A724345 | 2026-09-27 00:00 | spec | in-repo updated, PR #45 follow-up positivity contract (5.2a): HexaNTK_Review_Gehaertet.md |
| 1AAB1765CE69D520 | 2026-09-27 00:00 | src/toolkit | in-repo created, PR #45 follow-up timestep-contract regressions: test_hex_timestep_contract.py |

## src/toolkit/ — Post-merge review round 2 2026-09-27 (append-only, PR #45)

> Equalita round 2: bounds are now computed from the exact value of the GIVEN
> numbers.Real (Fraction), safety is checked exactly, and the AGENTS.md anchor
> plus the README toolkit counts are pinned by tests. Prior rows remain lineage.

| 5ACC8D1F335C55F7 | 2026-09-27 00:00 | src/toolkit | in-repo derived, PR #45 follow-up round 2 (exact given-Real bounds, doc anchors): test_hex_timestep_contract.py |

## src/toolkit/ — Codex review on PR #47 2026-09-28 (append-only)

> Operands are validated on their exact rational value; only a non-representable
> result raises (e.g. h=10**400, D_v=10**800 -> exactly 0.25). Prior rows remain lineage.

| 9BF8C7A71221F307 | 2026-09-28 00:00 | src/toolkit | in-repo derived, PR #47 Codex follow-up (exact operand validation): test_hex_timestep_contract.py |

## src/toolkit/ — review hardening 2026-09-27 (append-only, issues #40, #42)

> Review of main 9538e87: every finding reproduced before the fix
> (results/2026-09-27_review-hardening_local-gate.log). Resume now restores
> the EMA average and the best metric (verified against best.pt); the runner
> evaluates best every epoch and saves the final epoch; val_nrmse is the
> pooled relative L2 error; epoch/global_step/min_delta/decay/dt/trajectory_id
> contracts fail closed. Two new test modules (resume utils, warmstart utils)
> need their first rows here (SHA-First). Prior rows remain lineage.

| 42D60044E19B8342 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 #40 min_delta/step-count contract, durability commit, best+EMA resume state: checkpoint_integration_hex_v3.py |
| 00A84DBEEAE647D2 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 #42 precision-split dt keys fail closed, #40 trajectory_id numpy/bool/str contract: dataset_split_hex_v3.py |
| 4790DFE7CBA298A2 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 EMA decay contract [0, 1], strict on full-state load: ema_hex_v3.py |
| B4B2D20101A4A8CA | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 Empty_Validation kind documented: failure_signature_hex_v3.py |
| A39A16D67EFFAC0C | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 as_step_count, validate-before-restore, EMA resume state: resume_utils_hex_v3.py |
| D8A9ECF8874EF347 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 full resume (EMA + best), best every epoch, final-epoch state, real val_nrmse, config contract: runner_hex_v3.py |
| 2DEBCC0F014D7F11 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 regressions #40 counters/durability/resume best+EMA: test_checkpoint_integration_hex_v3.py |
| A072FA6B50E991D5 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 regressions #42 and #40 P3-1/5/6: test_dataset_split_hex_v3.py |
| 89BE5BA18AED0777 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 EMA decay and load-path tests: test_ema_hex_v3.py |
| B8A76790A0B83F81 | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 new test module (resume utils had none): test_resume_utils_hex_v3.py |
| 54C56D743B99827C | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 regressions resume equivalence, schedule, empty validation, nRMSE, config: test_runner_hex_v3.py |
| 53663241136220FA | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 new test module (warmstart 43% coverage): test_warmstart_utils_hex_v3.py |
| 45DE93FC82AEA5ED | 2026-09-27 00:00 | src/toolkit | in-repo derived, review 2026-09-27 fail-closed prefix collisions, skip_shape_mismatch, numpy._core first: warmstart_utils_hex_v3.py |

## src/toolkit/ — Codex review round on PR #46 (append-only, 2026-09-27)

> Three P2 findings, all reproduced and fixed: (1) a numerically better best.pt
> of another run or metric was adopted on resume -> run_id and metric name are
> now recorded and must match; (2) resuming with another ema_decay silently
> mixed two averages -> decay recorded, mismatch raises before any restore;
> (3) scripts/mutation_probe.py counted any nonzero exit as a kill -> baseline
> must be green and a kill needs executed, failing tests. Rows above remain lineage.

| F06CE491B62990BA | 2026-09-27 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: run_id + metric-name identity for best restore, ema_decay record: checkpoint_integration_hex_v3.py |
| 56735A1D24018408 | 2026-09-27 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: ema_decay recorded and checked before restore: resume_utils_hex_v3.py |
| 4721CC2E0CA4A9E4 | 2026-09-27 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: passes ema_decay and best_metric_name on resume: runner_hex_v3.py |
| 9B5DA9254E8CA458 | 2026-09-27 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: regressions foreign best.pt, metric switch, decay mismatch: test_checkpoint_integration_hex_v3.py |
| 0425499B2E3F9453 | 2026-09-27 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: regression resume with other ema_decay: test_runner_hex_v3.py |

## src/toolkit/ — review of PR #46, E0927-03 + H7 (append-only, 2026-09-28)

> Owner decision E0927-03 (issue #42): no trajectory in train AND val, always,
> independent of dt types and group_by_dt. The split unit is now the trajectory;
> dt groups of one trajectory stay together (before: 28/50 seeds split one
> trajectory under group_by_dt with dt 0.1+0.2). Runner test for resume with a
> switched best metric (Equalita H7). Rows above remain lineage.

| 8C279370377CAE96 | 2026-09-28 00:00 | src/toolkit | in-repo derived, E0927-03 trajectory is the split unit, override may not split a trajectory: dataset_split_hex_v3.py |
| 4CC7EC1399C817F1 | 2026-09-28 00:00 | src/toolkit | in-repo derived, E0927-03 invariant tests over seeds, single-dt split pinned: test_dataset_split_hex_v3.py |
| 8D8857A4ED6CF6F8 | 2026-09-28 00:00 | src/toolkit | in-repo derived, H7 regression resume with switched best metric: test_runner_hex_v3.py |

## src/toolkit/ — Codex review of PR #46 after merging main (append-only, 2026-09-28)

> PRRT_kwDOSwvSC86m2eei: EMA resume state now requires its decay on save and the
> current decay on load (EMADecayError, fail-closed; checkpoints without decay
> metadata resume only without EMA). PRRT_kwDOSwvSC86m2eeU: README counts pinned
> to the tree in TestDocsContract. Rows above remain lineage.

| BA047FF01BB4E3F5 | 2026-09-28 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: save_resume validates the EMA decay on every rank: checkpoint_integration_hex_v3.py |
| B9FD4DF90F15C832 | 2026-09-28 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: EMADecayError, decay mandatory on save and load: resume_utils_hex_v3.py |
| 48AC0F8C6AA0A75C | 2026-09-28 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: manager round-trip with decay, save/load/legacy decay contract: test_checkpoint_integration_hex_v3.py |
| 1D9EF5DEA81373F6 | 2026-09-28 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: TestEmaDecayContract: test_resume_utils_hex_v3.py |
| 5FB2BB8609C96209 | 2026-09-28 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: runner records decay, legacy resume rejected with EMA: test_runner_hex_v3.py |
| ED29A89E81B871F6 | 2026-09-28 00:00 | src/toolkit | in-repo derived, Codex review on PR #46: README counts pinned to the tree: test_hex_timestep_contract.py |

## src/toolkit/ — Runner evidence semantics 2026-10-04 (Codex)

> Validation no longer aliases loss to nRMSE, empty validation fails closed,
> configured best metrics must exist, and EMA/raw validation shares the canonical
> OperatorAdapter path. Prior rows remain lineage.

| C51BEA39593F07A7 | 2026-10-04 23:00 | src/toolkit | in-repo derived, codex/runner-evidence-semantics-p0: runner_hex_v3.py |
| BFD8DC30774789CF | 2026-10-04 23:00 | src/toolkit | in-repo derived, codex/runner-evidence-semantics-p0: test_runner_hex_v3.py |

## Integration probe step02_pr48 (append-only, 2026-10-05, vero/hexa-integration-probe)

> Probe-only pins for merged bytes. Prior rows remain lineage.

| 6E571FB9C282E945 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration probe step02_pr48 (merged bytes): runner_hex_v3.py |
| B40A2DCCC489FCCC | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration probe step02_pr48 (merged bytes): test_runner_hex_v3.py |

## src/toolkit/ — Warmstart/EMA coverage ratchet 2026-10-04 (Codex)

> Test-only salvage from the useful, still-valid parts of draft PR #20.
> No production-code semantics are changed; prior rows remain lineage.

| B5C8477B5F985FD3 | 2026-10-04 23:00 | src/toolkit | in-repo derived, codex/coverage-ratchet-warmstart-ema: test_ema_hex_v3.py |
| 665DC949ADA471EA | 2026-10-04 23:00 | src/toolkit | in-repo created, codex/coverage-ratchet-warmstart-ema: test_warmstart_utils_hex_v3.py |

## Integration probe step03_pr50 (append-only, 2026-10-05, vero/hexa-integration-probe)

> Probe-only pins for merged bytes. Prior rows remain lineage.

| 9A325FE96FA64572 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration probe step03_pr50 (merged bytes): test_ema_hex_v3.py |
| 665DC949ADA471EA | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration probe step03_pr50 (merged bytes): test_warmstart_utils_cov_hex_v3.py |
| 53663241136220FA | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration probe step03_pr50 (merged bytes): test_warmstart_utils_hex_v3.py |

## src/toolkit/ — MetricSpec v4 2026-10-04 (Codex)

> Adds explicit mean-of-per-sample nRMSE, forecast-only time aggregation,
> threshold-crossing terminology, a metric-spec digest, and legacy-report
> preservation. Existing v3 functions remain available for reproduction.

| DD71A9F23937E5D7 | 2026-10-04 23:00 | src/toolkit | in-repo derived, codex/metricspec-v4: benchmark_hex_v3.py |
| 1EA2A54085C9C5A4 | 2026-10-04 23:00 | src/toolkit | in-repo derived, codex/metricspec-v4: test_benchmark_hex_v3.py |

## Integration B1-decisions-E1-E6 (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 40161F27978DC8D3 | 2026-10-05 00:00 | scripts | in-repo derived, integration B1-decisions-E1-E6: engine_gate.py |
| AA0904D57AF71012 | 2026-10-05 00:00 | scripts | in-repo derived, integration B1-decisions-E1-E6: mutation_probe.py |
| 1FDD515C48BE308B | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B1-decisions-E1-E6: dcp_2rank_gloo_oracle.py |
| 5E189A1FC5A73D07 | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B1-decisions-E1-E6: dcp_bundle_2rank_oracle.py |
| 7C7806D9817628E9 | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B1-decisions-E1-E6: dcp_worldsize_change_oracle.py |
| 29DFF31B34EFD286 | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B1-decisions-E1-E6: distributed_checkpoint_bundle_v1.py |
| F33D9BBD8B056B3B | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B1-decisions-E1-E6: stateful_loader_resume_oracle.py |
| 83500C7EEC1D5B12 | 2026-10-05 00:00 | scripts | in-repo derived, integration B1-decisions-E1-E6: verify_sources.py |
| B54757BA32C68E50 | 2026-10-05 00:00 | spec | in-repo derived, integration B1-decisions-E1-E6: HexaNTK_Review_Gehaertet.md |
| 854EBC8CB813E22E | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B1-decisions-E1-E6: resume_utils_hex_v3.py |
| 9A238491660B94CA | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B1-decisions-E1-E6: runner_hex_v3.py |
| A8DD8B9F987443AB | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B1-decisions-E1-E6: test_resume_utils_hex_v3.py |
| D52C7C4AA03DD105 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B1-decisions-E1-E6: test_runner_hex_v3.py |
| EEFE5FBCEEB67ADE | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B1-decisions-E1-E6: test_verify_sources_gate.py |

## Integration B1-decisions-E1-E6-final (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 36D3CBADC59CE6C3 | 2026-10-05 00:00 | scripts | in-repo derived, integration B1-decisions-E1-E6-final: verify_sources.py |

## Integration B2-B3-thread-fixes (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 02F3C8E1BE282F1C | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B2-B3-thread-fixes: dcp_bundle_2rank_oracle.py |
| 688BCE7FF32501CA | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration B2-B3-thread-fixes: distributed_checkpoint_bundle_v1.py |
| B18E21FADC714D84 | 2026-10-05 00:00 | spec | in-repo derived, integration B2-B3-thread-fixes: METRIC_SPEC_v4.md |
| 319D9E0A8CB1697A | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: benchmark_hex_v3.py |
| A77713B3C2F450AB | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: checkpoint_integration_hex_v3.py |
| 4F1DE45D7416AAB8 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: runner_hex_v3.py |
| 45F2096FCADED21E | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: test_benchmark_hex_v3.py |
| 39C298784E6824E9 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: test_checkpoint_integration_hex_v3.py |
| 35931254F6B5D720 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: test_distributed_checkpoint_bundle_v1.py |
| 1A5842152C2CD33E | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: test_resume_utils_cov_hex_v3.py |
| ACDCAA5B545E7CEC | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration B2-B3-thread-fixes: test_runner_hex_v3.py |

## Integration R2-codex-pr58 (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 2922F97F47844325 | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration R2-codex-pr58: distributed_checkpoint_bundle_v1.py |
| 7B75D532ED7CE67A | 2026-10-05 00:00 | spec | in-repo derived, integration R2-codex-pr58: METRIC_SPEC_v4.md |
| BFDF3E26044116C0 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58: benchmark_hex_v3.py |
| 0F9EEA942316B6BA | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58: runner_hex_v3.py |
| E1B87B6B8B1D549E | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58: test_benchmark_hex_v3.py |
| 87144BAAED06222C | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58: test_distributed_checkpoint_bundle_v1.py |
| BB9F68C9BE2146D3 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58: test_runner_hex_v3.py |

## Integration R2-codex-pr58-path-unit (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 991FAA5046DEBD99 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58-path-unit: test_distributed_checkpoint_bundle_v1.py |

## Integration R2-codex-pr58-tests (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 36D725225BF19466 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58-tests: test_benchmark_hex_v3.py |
| CEE8332E93D341A9 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R2-codex-pr58-tests: test_distributed_checkpoint_bundle_v1.py |

## Integration R3-codex-pr58-round2 (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| AF58C837A63847CD | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration R3-codex-pr58-round2: distributed_checkpoint_bundle_v1.py |
| 120C32D0DC287451 | 2026-10-05 00:00 | scripts/oracles | in-repo derived, integration R3-codex-pr58-round2: stateful_loader_resume_oracle.py |
| FCD004306D3AEB06 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R3-codex-pr58-round2: runner_hex_v3.py |
| 6C34E8424D5800F1 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R3-codex-pr58-round2: test_distributed_checkpoint_bundle_v1.py |
| FF8594FFD085E64D | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R3-codex-pr58-round2: test_resume_utils_hex_v3.py |
| D061AF66600A09C6 | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R3-codex-pr58-round2: test_runner_hex_v3.py |

## Integration R3-test-assertion (append-only, 2026-10-05, vero/hexa-integration-2026-10-05)

> Pins for the integrated bytes of this block. Prior rows remain lineage.

| 99FA3780E73F53DA | 2026-10-05 00:00 | src/toolkit | in-repo derived, integration R3-test-assertion: test_runner_hex_v3.py |

## Issue #59 follow-ups (append-only, 2026-10-07, claude/hexa-ntk-project-overview-mzkd4p)

> Pins for the bytes of this block. Prior rows remain lineage.

| E7A3BD3FC8159373 | 2026-10-07 00:00 | scripts | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: mutation_probe.py |
| F765A1425BFA7CFE | 2026-10-07 00:00 | scripts/oracles | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: distributed_checkpoint_bundle_v1.py |
| 51013971AA5CB76F | 2026-10-07 00:00 | spec | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: METRIC_SPEC_v4.md |
| 412AA56028E8CDBF | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: benchmark_hex_v3.py |
| C0076272235EDB25 | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: dataset_split_hex_v3.py |
| 137812E571113CFC | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: test_benchmark_hex_v3.py |
| 76572D45CAC3C78B | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: test_dataset_split_hex_v3.py |
| B050C6EBDAD7E045 | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 DCP content fsync, v4 export, float32 dt: test_distributed_checkpoint_bundle_v1.py |


## src/toolkit/ — ReferenceSpec v1 2026-09-23 (append-only)

> New in-repo ReferenceSpec implementation and contract tests. SHA prefixes are
> filled from the fail-closed provenance gate before review readiness.

| 892D90A81D2DE830 | 2026-09-23 00:00 | src/toolkit | in-repo created, ReferenceSpec v1: reference_spec_hex_v3.py |
| 74158FD15466A368 | 2026-09-23 00:00 | src/toolkit | in-repo created, ReferenceSpec v1 tests: test_reference_spec_hex_v3.py |

## ReferenceSpec v1 integration (PR #33) (append-only, 2026-10-07, claude/hexa-ntk-project-overview-mzkd4p)

> Pins for the bytes of this block. Prior rows remain lineage.

| 1BE50B493049465C | 2026-10-07 00:00 | spec | in-repo derived, PR #33 ReferenceSpec v1 contract, merged into the issue #59 / Phase 0 branch: REFERENCE_SPEC_v1.md |
| 84A83BFDA8185621 | 2026-10-07 00:00 | src/toolkit | in-repo derived, PR #33 ReferenceSpec v1 contract at head 932e9f9 (the 2026-09-23 pins predate its last hardening commits): reference_spec_hex_v3.py |
| 8E5CFC60C7267FAC | 2026-10-07 00:00 | src/toolkit | in-repo derived, PR #33 ReferenceSpec v1 contract at head 932e9f9 (the 2026-09-23 pins predate its last hardening commits): test_reference_spec_hex_v3.py |

## Reality Anchor Phase 0a hex-heat-tri (#60) (append-only, 2026-10-07, claude/hexa-ntk-project-overview-mzkd4p)

> Pins for the bytes of this block. Prior rows remain lineage.

| B907BF72F3A9D6D3 | 2026-10-07 00:00 | spec | in-repo derived, Phase 0a reference case hex-heat-tri, W1-K08: REFERENCE_CASE_HEX_HEAT_TRI_v1.md |
| A2C90CF65D11EE6F | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0a reference case hex-heat-tri, W1-K08: reference_case_hex_v3.py |
| 7D5D372881BB4A20 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0a reference case hex-heat-tri, W1-K08: test_reference_case_hex_v3.py |
| 5BE5EBA7E235317E | 2026-10-07 00:00 | scripts/oracles | in-repo derived, Phase 0a reference case hex-heat-tri, W1-K08: hex_heat_tri_reference_oracle.py |
| 4C43E5DAA853E381 | 2026-10-07 00:00 | scripts | in-repo derived, Phase 0a reference case hex-heat-tri, W1-K08: mutation_probe.py |

## Phase 0a self-review: Celik refinement ratio (append-only, 2026-10-07, claude/hexa-ntk-project-overview-mzkd4p)

> Pins for the bytes of this block. Prior rows remain lineage.

| E97EDC20216DC873 | 2026-10-07 00:00 | spec | in-repo derived, Phase 0a self-review, refinement ratio r > 1.3 (Celik 2008): REFERENCE_CASE_HEX_HEAT_TRI_v1.md |
| A84C3F4971B1B6AD | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0a self-review, refinement ratio r > 1.3 (Celik 2008): reference_case_hex_v3.py |
| 1B1D7386C8E3952A | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0a self-review, refinement ratio r > 1.3 (Celik 2008): test_reference_case_hex_v3.py |

## Reality Anchor Phase 0b: torus, MMS, solver layer (#60) (append-only, 2026-10-07, claude/hexa-ntk-project-overview-mzkd4p)

> Pins for the bytes of this block. Prior rows remain lineage.

| 2A4C4D0DFDA9B63A | 2026-10-07 00:00 | scripts | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: mutation_probe.py |
| 0CC4857820C31E00 | 2026-10-07 00:00 | scripts/oracles | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: hex_phase0_reference_oracle.py |
| 7B01D64FB125C95C | 2026-10-07 00:00 | spec | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: HEX_FV_SOLVER_v1.md |
| 591AF4505C676D73 | 2026-10-07 00:00 | spec | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: REFERENCE_CASES_HEX_PHASE0B_v1.md |
| 4D90EEA7AECB7913 | 2026-10-07 00:00 | spec | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: REFERENCE_CASE_HEX_HEAT_TRI_v1.md |
| E73B0159AD87B43A | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: hex_fv_solver_hex_v3.py |
| CA7F77E711CF94FC | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: test_hex_fv_solver_hex_v3.py |
| 6E97268A81CF9B9D | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: reference_case_hex_v3.py |
| 932549A2E8F158FC | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 0b hex-heat-torus + hex-mms-tri + hex FV solver layer, W1-K08: test_reference_case_hex_v3.py |

## Phase 1 instruments: Crank-Nicolson, T1 task, preregistration draft (#60) (append-only, 2026-10-07, claude/hexa-ntk-project-overview-mzkd4p)

> Pins for the bytes of this block. Prior rows remain lineage.

| F9D54B4D541B71ED | 2026-10-07 00:00 | scripts | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: mutation_probe.py |
| 7AF057326D34E5D9 | 2026-10-07 00:00 | spec | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: HEX_FV_SOLVER_v1.md |
| CFED3030667A3155 | 2026-10-07 00:00 | spec | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: HEAT_OPERATOR_TASK_v1.md |
| 599E9065E77427F7 | 2026-10-07 00:00 | spec | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: PREREGISTRATION_PHASE1_v1.md |
| C79474FB3B42A241 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: hex_fv_solver_hex_v3.py |
| 1FC5DA42498FCF93 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: test_hex_fv_solver_hex_v3.py |
| C11A3434A3C95697 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: heat_operator_task_hex_v3.py |
| 57B53E08ECBFAE83 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase 1 instruments (CN baseline, T1 hex-heat-operator) and preregistration DRAFT, W1-K08: test_heat_operator_task_hex_v3.py |

## Independent PR #61 hardening — GPT-5.6 Sol (append-only, 2026-10-07)

> Independent review of exact head 1acca25: recompute ReferenceSpec observed
> order, bind T1 lattice/coefficients into dataset integrity, fail closed on
> negative H1 energy, and remove the confounded pure-BC label from the torus
> OOD axis. Prior rows remain lineage.

| F386BDF9F14F6022 | 2026-10-07 00:00 | spec | in-repo derived, independent PR #61 credibility hardening: REFERENCE_SPEC_v1.md |
| 84DAB72D604BCA2B | 2026-10-07 00:00 | src/toolkit | in-repo derived, independent PR #61 credibility hardening: reference_spec_hex_v3.py |
| 012B910B89916082 | 2026-10-07 00:00 | src/toolkit | in-repo derived, independent PR #61 credibility hardening: test_reference_spec_hex_v3.py |
| C441BBE421F690A7 | 2026-10-07 00:00 | spec | in-repo derived, independent PR #61 T1 evidence hardening: HEAT_OPERATOR_TASK_v1.md |
| 9EBBA2DBC6724B91 | 2026-10-07 00:00 | spec | in-repo derived, independent PR #61 preregistration hardening: PREREGISTRATION_PHASE1_v1.md |
| 8142EE80BA07B24E | 2026-10-07 00:00 | src/toolkit | in-repo derived, independent PR #61 T1 evidence hardening: heat_operator_task_hex_v3.py |
| 9905598D73DAB0B1 | 2026-10-07 00:00 | src/toolkit | in-repo derived, independent PR #61 T1 evidence hardening: test_heat_operator_task_hex_v3.py |
| E8BA656865FF9032 | 2026-10-07 00:00 | spec | in-repo derived, independent PR #61 formula-text correction after CI review: REFERENCE_SPEC_v1.md |

## dt grouping quantisation contract (#59) — GPT-5.6 Sol (append-only, 2026-10-07)

> Close the ambiguous negative-ndigits path: decimal quantisation is None or a
> non-negative number of decimal places. Prior rows remain lineage.

| 3C9695B66E17255F | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 dt quantisation contract: dataset_split_hex_v3.py |
| 64C9F1BDB1FD7B49 | 2026-10-07 00:00 | src/toolkit | in-repo derived, issue #59 dt quantisation contract: test_dataset_split_hex_v3.py |

> **2026-10-12, PR #61 P1 (CG stopping rule).** `conjugate_gradient` now decides
> `||b - A x||_2 <= rtol ||b||_2` on the true residual (spec/HEX_FV_SOLVER_v1.md
> section 5). Consequence: Phase 0b I1 fails on N=192 (true residual stagnates
> at 2.34e-13 > 1e-13); the threshold is unchanged (owner decision). Prior rows
> remain lineage.

| CAB44CD8B761E223 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 P1 CG true-residual stopping rule (spec section 5): hex_fv_solver_hex_v3.py |
| 8A70864BFFFCE627 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 P1 CG true-residual stopping rule (spec section 5): test_hex_fv_solver_hex_v3.py |
| 0F496A82B8D39E49 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 P1 CG true-residual stopping rule (spec section 5): reference_case_hex_v3.py |
| A534D04BAAA1075B | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 P1 CG true-residual stopping rule (spec section 5): test_reference_case_hex_v3.py |
| 2CC63B7B63B566D3 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 P1 CG true-residual stopping rule (spec section 5): HEX_FV_SOLVER_v1.md |
| E7E3849689E6F44B | 2026-10-12 00:00 | scripts | in-repo derived, 2026-10-12 PR #61 P1 CG true-residual stopping rule (spec section 5): mutation_probe.py |
| A0E8AFC37C6782D1 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 P1 test hardening (crash is an assertion failure): test_reference_case_hex_v3.py |
| BD4C5559B4B4B6CD | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 reject non-positive conductance arrays: hex_fv_solver_hex_v3.py |
| BB64FA00F04987A9 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 reject non-positive conductance arrays: test_hex_fv_solver_hex_v3.py |
| 6D37E04541C52F33 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 Codex P2 reject non-positive conductance arrays: HEX_FV_SOLVER_v1.md |
| 2B1529B0FB815450 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 overflow-safe CG rhs norm (exact power-of-two scaling): hex_fv_solver_hex_v3.py |
| CEEE96C6CA0BD802 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 overflow-safe CG rhs norm (exact power-of-two scaling): test_hex_fv_solver_hex_v3.py |
| AFA0C6BFE9827222 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 Codex P2 overflow-safe CG rhs norm (exact power-of-two scaling): HEX_FV_SOLVER_v1.md |
| 3ACF36EB34286B1A | 2026-10-12 00:00 | scripts | in-repo derived, 2026-10-12 PR #61 Codex P2 overflow-safe CG rhs norm (exact power-of-two scaling): mutation_probe.py |
| 03C9A61A6B74D006 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 GPT6 W9-F01 canonical lattice contract: hex_fv_solver_hex_v3.py |
| 22885F2D2B0CEB3A | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 GPT6 W9-F01 canonical lattice contract: test_hex_fv_solver_hex_v3.py |
| 11815B955B7ADDA5 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 GPT6 W9-F01 canonical lattice contract: HEX_FV_SOLVER_v1.md |
| 675C90BC29E4AC30 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 per-sample H1 negative-energy band: heat_operator_task_hex_v3.py |
| 8FA2B49EDEAA92A6 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 per-sample H1 negative-energy band: test_heat_operator_task_hex_v3.py |
| 796B7DF840C87D64 | 2026-10-12 00:00 | scripts | in-repo derived, 2026-10-12 PR #61 Codex P2 M49 retargeted, per-sample band mutant: mutation_probe.py |
| DD05384B671624BE | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 test hardening (failed rescaled solve is an assertion failure): test_hex_fv_solver_hex_v3.py |
| 7711B0D09ADF1C45 | 2026-10-12 00:00 | scripts/oracles | in-repo derived, 2026-10-12 PR #61 Codex P2 evidence writers fail closed on an unbound source revision: hex_heat_tri_reference_oracle.py |
| 1C0CD9DC2F08626F | 2026-10-12 00:00 | scripts/oracles | in-repo derived, 2026-10-12 PR #61 Codex P2 evidence writers fail closed on an unbound source revision: hex_phase0_reference_oracle.py |
| 7338EDC5172914B4 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 evidence writers fail closed on an unbound source revision: test_reference_oracle_source_binding.py |

| D5D9EF2923B2C07C | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 underflow-safe true CG residual norm: hex_fv_solver_hex_v3.py |
| 823A6B4BC89BD24C | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 underflow-safe true CG residual norm: test_hex_fv_solver_hex_v3.py |
| D8CBCF33A208AF2B | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 metric inputs exactly [S, M], scaled L2/max norms: heat_operator_task_hex_v3.py |
| 3F1667E3CE9AA1C9 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 metric inputs exactly [S, M], scaled L2/max norms: test_heat_operator_task_hex_v3.py |
| 723931AABC8DD449 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 Codex P2 metric inputs exactly [S, M], scaled L2/max norms: HEAT_OPERATOR_TASK_v1.md |
| 4063390225430176 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 manifest task_id checked, sample ids and seed exact: heat_operator_task_hex_v3.py |
| 833FF2BEECC507B3 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 manifest task_id checked, sample ids and seed exact: test_heat_operator_task_hex_v3.py |
| 495893B4DE75E0D6 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 Codex P2 manifest task_id checked, sample ids and seed exact: HEAT_OPERATOR_TASK_v1.md |
| AF7D1DFFFEA29988 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 oscillatory study serialised as negative evidence: reference_case_hex_v3.py |
| 3925442C24A56C39 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 oscillatory study serialised as negative evidence: test_reference_case_hex_v3.py |
| BA52937C53F030BE | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 Codex P2 oscillatory study serialised as negative evidence: REFERENCE_CASE_HEX_HEAT_TRI_v1.md |
| 008ECFEDAA323F20 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 PR #61 Codex P2 CG underflow rule; measured residual replacement keeping p rejected: HEX_FV_SOLVER_v1.md |
| FB8C074236D46EB4 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 PR #61 Codex P2 underflow test fails by assertion for any exception type: test_hex_fv_solver_hex_v3.py |

> **2026-10-12, E1012-07 = A (CG stopping rule V2).** New spec
> `spec/HEX_FV_SOLVER_v2.md`: accept `||b - A x|| <= tol_eff ||b||`,
> `tol_eff = max(rtol, c u (|| |A||x| || + ||b||) / ||b||)`, `c = 8` for the hex
> operator, status `converged` / `at_rounding_floor`, backward error reported.
> Phase 0b I1 is judged by V2; the V1 rule stays the solver default and the V1
> verdict of I1 (red on N=192) stays as pinned negative evidence. The I1
> mutant of `mutation_probe.py` follows the rule into `_i1_level_holds`. Prior
> rows remain lineage.

| 95F135F92D66644F | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: hex_fv_solver_hex_v3.py |
| 8162854050D99784 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: test_hex_fv_solver_hex_v3.py |
| BF172F48069DCE33 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: reference_case_hex_v3.py |
| 2728169C296B2886 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: test_reference_case_hex_v3.py |
| E70C1C24727BE491 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: HEX_FV_SOLVER_v1.md |
| 025012A9B9F8E024 | 2026-10-12 00:00 | spec | in-repo new, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: HEX_FV_SOLVER_v2.md |
| 34B1815ACAD6ECB2 | 2026-10-12 00:00 | spec | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: REFERENCE_CASES_HEX_PHASE0B_v1.md |
| 9B689DCC93F9B9F2 | 2026-10-12 00:00 | scripts | in-repo derived, 2026-10-12 E1012-07 CG stopping rule V2 (rounding floor), Phase 0b I1 judged by V2, V1 kept as negative evidence: mutation_probe.py |
| 725151FC09B80F9C | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 V2 non-finite floor test fails by assertion for any exception type: test_hex_fv_solver_hex_v3.py |
| F70F0D7AB9D8444E | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 I1 level field cg_converged only where rtol was reached, cg_returned for I1: reference_case_hex_v3.py |
| 71769EC73D62DE94 | 2026-10-12 00:00 | src/toolkit | in-repo derived, 2026-10-12 E1012-07 I1 level field cg_converged only where rtol was reached, cg_returned for I1: test_reference_case_hex_v3.py |
| E6BE1CB1FEF2FFD7 | 2026-10-13 00:00 | src/toolkit | in-repo new, 2026-10-13 spectral audit B1 (input Jacobian projected on the T1 modes, fail-closed): spectral_audit_hex_v3.py |
| 0D37A6EDD1C091C9 | 2026-10-13 00:00 | src/toolkit | in-repo new, 2026-10-13 spectral audit B1 (input Jacobian projected on the T1 modes, fail-closed): test_spectral_audit_hex_v3.py |
| 763B5F2160112190 | 2026-10-13 00:00 | src/toolkit | in-repo new, 2026-10-13 spectral audit B2 (oracles: semidiscrete semigroup, Crank-Nicolson, negative controls, metamorphic): test_spectral_audit_oracles_hex_v3.py |
| 880A7A1923CBBC0D | 2026-10-13 00:00 | src/toolkit | in-repo derived, 2026-10-13 spectral audit DK-SA03/DK-SA09 were BLIND: base-point NaN test, coupling-only verdict: test_spectral_audit_hex_v3.py |
| EA13FFBFE0DEE643 | 2026-10-13 00:00 | src/toolkit | in-repo derived, 2026-10-13 spectral audit DK-SA03/DK-SA09 were BLIND: base-point NaN test, coupling-only verdict: test_spectral_audit_oracles_hex_v3.py |
| 28D86FE9CC41299B | 2026-10-13 00:00 | src/toolkit | in-repo new, 2026-10-13 B3 linear POD-ridge baseline with leakage guard, checked by the spectral audit: linear_baseline_hex_v3.py |
| 35F70875438E85C4 | 2026-10-13 00:00 | src/toolkit | in-repo new, 2026-10-13 B3 linear POD-ridge baseline with leakage guard, checked by the spectral audit: test_linear_baseline_hex_v3.py |
| 76D0289C9F3E1531 | 2026-10-13 00:00 | src/toolkit | in-repo derived, 2026-10-13 DK-LB04 was red by IndexError only: all-zero training test fails by assertion: test_linear_baseline_hex_v3.py |
| 02C803DBBE6DEC98 | 2026-10-13 00:00 | src/toolkit | in-repo derived, 2026-10-13 B4 citation narrowed to Higham 2002 section 3.1: spectral_audit_hex_v3.py |
| 996CB2636D266724 | 2026-10-13 00:00 | spec | in-repo new, 2026-10-13 B4 spectral audit and linear POD-ridge baseline contract (secondary instrument, not preregistered): SPECTRAL_AUDIT_v1.md |
| 3EC5B4A4B6B3C5DA | 2026-10-13 13:13 | spec | in-repo derived, owner decision 2026-10-13 (spectral audit adopted as secondary measurement): PREREGISTRATION_PHASE1_v1.md |
| 29C3C1737A70F951 | 2026-10-13 13:13 | spec | in-repo derived, owner decision 2026-10-13 (spectral audit adopted as secondary measurement): SPECTRAL_AUDIT_v1.md |
## Phase-1 external GINO adapter v1 — GPT-5.6 Sol (append-only, 2026-10-07)

> Optional neuraloperator==2.0.0 adapter, synthetic forward smoke and explicit
> geometry/claim contract. No training or held-out test access.

| BF4314F84A2CC2A0 | 2026-10-07 00:00 | spec | in-repo derived, Phase-1 external GINO adapter contract: GINO_ADAPTER_PHASE1_v1.md |
| 1C275A6198354313 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase-1 external GINO adapter: gino_adapter_hex_v3.py |
| FBF08A0858F074F0 | 2026-10-07 00:00 | src/toolkit | in-repo derived, Phase-1 GINO adapter contract/smoke tests: test_gino_adapter_hex_v3.py |

## Phase-1 GINO adapter — repo-gate SHA correction (append-only, 2026-10-07)

> Authoritative prefixes below are the values computed by
> scripts/verify_sources.py from the GitHub checkout. They supersede the
> earlier connector-side pre-write hashes without deleting lineage.

| EED780CF4C2653DE | 2026-10-07 00:00 | spec | repo-gate verified current bytes: GINO_ADAPTER_PHASE1_v1.md |
| 953D456F86FC9276 | 2026-10-07 00:00 | src/toolkit | repo-gate verified current bytes: gino_adapter_hex_v3.py |
| 386F8AD29D21BE33 | 2026-10-07 00:00 | src/toolkit | repo-gate verified current bytes: test_gino_adapter_hex_v3.py |


## Independent GINO adapter review hardening (2026-10-11; stacked on PR #62)

> Append-only pin for the canonical lattice guard, actual backend-version validation,
> N=32 fixed radius, geometric and config digests in tests.

| 198BC9DEA76DE6B2 | 2026-10-11 00:00 | src/toolkit | in-repo derived, independent GINO review hardening: gino_adapter_hex_v3.py |
| 238B26A645BD6656 | 2026-10-11 00:00 | src/toolkit | in-repo derived, independent GINO review hardening: test_gino_adapter_hex_v3.py |
| 4A193E9774BB32DA | 2026-10-11 00:01 | src/toolkit | in-repo derived, Wave17 CI Ruff E501 regression correction: test_gino_adapter_hex_v3.py |


## Independent Wave18 GINO device/dtype and synthetic gradient hardening (2026-10-11)

> Appended on reviewed PR63 head, no V1 MMS/preregistrated training changes.

| 650AED2652C23789 | 2026-10-11 03:45 | src/toolkit | in-repo derived, Wave18 device/dtype/autograd and synthetic optimizer regression: gino_adapter_hex_v3.py |
| 74196F46C89AF814 | 2026-10-11 03:45 | src/toolkit | in-repo derived, Wave18 device/dtype/autograd and synthetic optimizer regression: test_gino_adapter_hex_v3.py |
| 20451528C1C82C41 | 2026-10-11 04:45 | src/toolkit | in-repo derived, Wave19 bounded early GINO lattice preflight: gino_adapter_hex_v3.py |
| 7C7EF604A3E2BD7D | 2026-10-11 04:45 | src/toolkit | in-repo derived, Wave19 bounded early GINO lattice preflight: test_gino_adapter_hex_v3.py |

## Wave19 resource-budget hardening final bytes
| 512A666E4213BE26 | 2026-10-11 04:50 | src/toolkit | in-repo derived, Wave19 final budgeted GINO preflight: gino_adapter_hex_v3.py |
| 8F37B365FE332FCA | 2026-10-11 04:50 | src/toolkit | in-repo derived, Wave19 final budgeted GINO preflight: test_gino_adapter_hex_v3.py |
| 9F91DCBDC101FD94 | 2026-10-11 05:00 | src/toolkit | in-repo derived, Wave20 combined spectral-memory guard: gino_adapter_hex_v3.py |
| 09ED11DAEB4341A7 | 2026-10-11 05:00 | src/toolkit | in-repo derived, Wave20 regression tests: test_gino_adapter_hex_v3.py |
| BFC8D4BD243E2982 | 2026-10-11 05:00 | spec | in-repo derived, Wave20 explicit operational v2 contract: GINO_ADAPTER_PHASE1_v2.md |
| D3F24028185AEF60 | 2026-10-13 10:40 | src/toolkit | in-repo derived, float64/complex-dtype guard after real neuraloperator 2.0.0 run: gino_adapter_hex_v3.py |
| 67119E4E5E380C72 | 2026-10-13 10:40 | src/toolkit | in-repo derived, real-backend float64 refusal + complex-dtype tests: test_gino_adapter_hex_v3.py |
| 3ED18F2893BD0265 | 2026-10-13 10:40 | spec | in-repo derived, dtype contract + radius-tie error class (measured): GINO_ADAPTER_PHASE1_v2.md |

## CG V2 tests: BLAS-kernel-independent premise (append-only, 2026-10-14)

> PR #61 head 6d219d9 was red in `tests (cpu)`: two V2 tests assumed rtol=1e-16
> is unreachable for the n=12 system, which holds on the SkylakeX/Sandybridge
> OpenBLAS kernels but not on Haswell/Zen/Prescott (the CI run failed the same way).
> Prior rows remain lineage.

| D58885C8EA67AE42 | 2026-10-14 00:00 | src/toolkit | in-repo derived, 2026-10-14 CG V2 tests use _RTOL_BELOW_ROUNDING=1e-17 (kernel-independent stagnation premise), scaling test pins status: test_hex_fv_solver_hex_v3.py |

| F80BB66072969523 | 2026-10-15 00:00 | spec | in-repo derived, 2026-10-15 E1015M-01 D5 = CPU entered from the approved source, D4 grid and D5 machine still open, status stays DRAFT: PREREGISTRATION_PHASE1_v1.md |

> **2026-10-15, hardening negative-first (B3a, B4, B9, B6).** GINO adapter: float64
> refusal over every submodule; runtime radius-tie refusal in build_gino and
> prepare_gino_batch. POD-ridge: content leakage via canonical row hashes
> (-0.0 -> 0.0). Spectral audit: determinism preflight (two forwards bitwise
> equal, global RNG unchanged), counted in the evaluation budget. Prior rows
> remain lineage.

| E209AE93528788AE | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): gino_adapter_hex_v3.py |
| 8625301D301E8588 | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): test_gino_adapter_hex_v3.py |
| E06B6E507C83A789 | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): linear_baseline_hex_v3.py |
| 65676123D70A84DE | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): test_linear_baseline_hex_v3.py |
| CCDEFBC9270C645A | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): spectral_audit_hex_v3.py |
| 7EC0CFA6715BC616 | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): test_spectral_audit_hex_v3.py |
| 1314D4BF9583957B | 2026-10-15 00:00 | src/toolkit | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): test_spectral_audit_oracles_hex_v3.py |
| 6DA42EA6DFEDF763 | 2026-10-15 00:00 | spec | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): GINO_ADAPTER_PHASE1_v2.md |
| D1D3D3B2D2DB39A7 | 2026-10-15 00:00 | spec | in-repo derived, 2026-10-15 hardening B3a/B4/B9/B6 (negative-first, mutants in results/): SPECTRAL_AUDIT_v1.md |
| 2EF9B114873DAFF8 | 2026-10-16 | src/toolkit | Codex R on #61 dd24538 (V2 last-iterate, canonical lattice, dataset [S,M], GINO config binding): hex_fv_solver_hex_v3.py |
| 6D8721D56E9B9942 | 2026-10-16 | src/toolkit | Codex R on #61 dd24538 (V2 last-iterate, canonical lattice, dataset [S,M], GINO config binding): test_hex_fv_solver_hex_v3.py |
| 5F14BC566BD97CE8 | 2026-10-16 | src/toolkit | Codex R on #61 dd24538 (V2 last-iterate, canonical lattice, dataset [S,M], GINO config binding): heat_operator_task_hex_v3.py |
| C2E9300E82426EA8 | 2026-10-16 | src/toolkit | Codex R on #61 dd24538 (V2 last-iterate, canonical lattice, dataset [S,M], GINO config binding): test_heat_operator_task_hex_v3.py |
| A18A6C82BB0DC292 | 2026-10-16 | src/toolkit | Codex R on #61 dd24538 (V2 last-iterate, canonical lattice, dataset [S,M], GINO config binding): gino_adapter_hex_v3.py |
| 55DCBCF24EFAB6D4 | 2026-10-16 | src/toolkit | Codex R on #61 dd24538 (V2 last-iterate, canonical lattice, dataset [S,M], GINO config binding): test_gino_adapter_hex_v3.py |

## PR #75 engine-ownership wording (append-only, 2026-10-14, fix/public-metadata-claims)

> Docstring only: the engine's maintenance location is open (Issue #74). Prior rows remain lineage.

| 54464888B78D897F | 2026-10-14 00:00 | scripts | in-repo derived, PR #75 engine-ownership wording: engine_gate.py |

| 73DB4059487654BA | 2026-10-16 | src/toolkit | merge #61 1b9c2c4 + CN oracle tolerance derived from CG rtol (E5): gino_adapter_hex_v3.py |
| 5822365C94CED266 | 2026-10-16 | src/toolkit | merge #61 1b9c2c4 + CN oracle tolerance derived from CG rtol (E5): test_gino_adapter_hex_v3.py |
| 3176497F2398A499 | 2026-10-16 | src/toolkit | merge #61 1b9c2c4 + CN oracle tolerance derived from CG rtol (E5): test_spectral_audit_oracles_hex_v3.py |

| BEAD5188822CAE4A | 2026-10-16 | src/toolkit | PARAM_NTK_v1 (E1015M-03): parameter NTK, float64 shim + float32 cross-check: param_ntk_hex_v3.py |
| EB2540E4E6DF9FAC | 2026-10-16 | src/toolkit | PARAM_NTK_v1 (E1015M-03): parameter NTK, float64 shim + float32 cross-check: test_param_ntk_hex_v3.py |
| 08BA7746C3BBE57A | 2026-10-16 | src/toolkit | PARAM_NTK_v1 (E1015M-03): parameter NTK, float64 shim + float32 cross-check: test_gino_adapter_hex_v3.py |
| 0FFA4E5D26AEDAF1 | 2026-10-16 | spec | PARAM_NTK_v1 (E1015M-03): parameter NTK, float64 shim + float32 cross-check: PARAM_NTK_v1.md |

| 0409908D3F5BB815 | 2026-10-16 | src/toolkit | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): param_ntk_hex_v3.py |
| 02CA14BCB98BA89D | 2026-10-16 | src/toolkit | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): test_param_ntk_hex_v3.py |
| 3CB31A92B9ED1DD7 | 2026-10-16 | src/toolkit | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): linear_baseline_hex_v3.py |
| CC76BABD1ABCEB68 | 2026-10-16 | src/toolkit | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): test_linear_baseline_hex_v3.py |
| 12AD7404789A08D5 | 2026-10-16 | src/toolkit | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): spectral_audit_hex_v3.py |
| E2F65F122FE10146 | 2026-10-16 | src/toolkit | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): test_spectral_audit_hex_v3.py |
| 83BC52A73A92B66F | 2026-10-16 | spec | Codex R on #71 0372a0f (param NTK: eval/orthonormal/device; ridge scaling; scaled spectral norms; spec status): SPECTRAL_AUDIT_v1.md |

## PR #71 FD check on the kernel rows (append-only, 2026-10-17)

> Pins for the bytes of this block. Prior rows remain lineage.

| A07219EA8B48FAFC | 2026-10-17 00:00 | src/toolkit | FD check validates the kernel rows mode by mode (007acc2 v6 finding, 2026-10-17): param_ntk_hex_v3.py |
| 2D71C953BB65872E | 2026-10-17 00:00 | src/toolkit | FD check validates the kernel rows mode by mode (007acc2 v6 finding, 2026-10-17): test_param_ntk_hex_v3.py |

## Issue #76 Codex follow-up to #71 (append-only, 2026-10-17)

> Pins for the bytes of this block. Prior rows remain lineage.

| 9E5E59D9397613A3 | 2026-10-17 12:00 | src/toolkit | Codex follow-up to #71 (issue #76): linear_baseline_hex_v3.py |
| 47C2D0A9D4B6D514 | 2026-10-17 12:00 | src/toolkit | Codex follow-up to #71 (issue #76): param_ntk_hex_v3.py |
| 5EFC3E34567E1F28 | 2026-10-17 12:00 | src/toolkit | Codex follow-up to #71 (issue #76): spectral_audit_hex_v3.py |
| 1013013F44771EDD | 2026-10-17 12:00 | src/toolkit | Codex follow-up to #71 (issue #76): test_linear_baseline_hex_v3.py |
| EFE1C5D512872227 | 2026-10-17 12:00 | src/toolkit | Codex follow-up to #71 (issue #76): test_param_ntk_hex_v3.py |
| BA8531392DA74D11 | 2026-10-17 12:00 | src/toolkit | Codex follow-up to #71 (issue #76): test_spectral_audit_hex_v3.py |
| F37C83501D40A4A8 | 2026-10-17 12:00 | spec | Codex follow-up to #71 (issue #76): PARAM_NTK_v1.md |
| FE8BE1A0DD5372F3 | 2026-10-17 12:00 | spec | Codex follow-up to #71 (issue #76): SPECTRAL_AUDIT_v1.md |

## PR #77 Codex round (append-only, 2026-10-17)

> Pins for the bytes of this block. Prior rows remain lineage.

| 56E08D448D0D8312 | 2026-10-17 13:00 | src/toolkit | Codex round on #77 (torch_device under auto, alpha underflow): linear_baseline_hex_v3.py |
| DEE4F9877D3084B6 | 2026-10-17 13:00 | src/toolkit | Codex round on #77 (torch_device under auto, alpha underflow): spectral_audit_hex_v3.py |
| 2B2B46B400902638 | 2026-10-17 13:00 | src/toolkit | Codex round on #77 (torch_device under auto, alpha underflow): test_linear_baseline_hex_v3.py |
| 0E250206AC0EF5E9 | 2026-10-17 13:00 | src/toolkit | Codex round on #77 (torch_device under auto, alpha underflow): test_spectral_audit_hex_v3.py |

## Phase 1 protocol instruments + D4 radius-tie survey (append-only, 2026-10-19, claude/hexa-ntk-neural-operator-sh43u7)

> Pins for the bytes of this block. Prior rows remain lineage.

| 5C684F9C961FF410 | 2026-10-19 00:00 | src/toolkit | in-repo created, Phase 1 protocol instruments (spec/PHASE1_PROTOCOL_v1.md): phase1_protocol_hex_v3.py |
| C05A442FA9716B6D | 2026-10-19 00:00 | src/toolkit | in-repo created, oracles/negative controls for the protocol instruments: test_phase1_protocol_hex_v3.py |
| F54A49A15D157F5F | 2026-10-19 00:00 | spec | in-repo created, contract for preregistration sections 4-7: PHASE1_PROTOCOL_v1.md |
| B63BAD75B28B4D96 | 2026-10-19 00:00 | spec | cross-reference to PHASE1_PROTOCOL_v1 + D4 radius-tie decision support (no decision, status DRAFT unchanged): PREREGISTRATION_PHASE1_v1.md |
| 92C3031ECC5476D4 | 2026-10-19 00:00 | spec | amendment 2026-10-19 radius-tie survey (decision support only): GINO_ADAPTER_PHASE1_v2.md |
| D4D36437B9A9B2B7 | 2026-10-19 00:00 | scripts/oracles | in-repo created, D4 decision support with the adapter tie rule: gino_radius_tie_survey.py |

## Phase 1 protocol tests: asymmetric latency designs (append-only, 2026-10-19, claude/hexa-ntk-neural-operator-sh43u7)

> Pin for the bytes of this block. Prior rows remain lineage.

| 1ED5FF0D1DD2F535 | 2026-10-19 12:00 | src/toolkit | mutation probe in git clones (M09 median->mean survived a symmetric design): asymmetric latency designs: test_phase1_protocol_hex_v3.py |

## Phase 1 protocol review fixes (append-only, 2026-10-20, claude/hexa-ntk-neural-operator-sh43u7)

> Pins for the bytes of each fix block (Equalita review of f1b54bc). Prior rows remain lineage; the last row per file is authoritative.

| 77321258A0FF2A58 | 2026-10-20 10:45 | src/toolkit | F-E1: decide_test_set bound to the preregistered statistic (0.95 / 10000 / 0.25, single-source constants), DecisionInputError, verdict carries the summary: phase1_protocol_hex_v3.py |
| 67AA8F179A1AC793 | 2026-10-20 10:45 | src/toolkit | F-E1 tests: confidence-0.5 flip refused, malformed summaries fail closed: test_phase1_protocol_hex_v3.py |
| 577A6CD39743FA8F | 2026-10-20 10:45 | spec | F-E1 amendment to section 5 (binding to the preregistered statistic): PHASE1_PROTOCOL_v1.md |
| 69860D34BC97A56D | 2026-10-20 10:35 | src/toolkit | F-E1 test asserts the "gino" key before reading it (mutant to_dict-without-gino died by KeyError, not by assertion): test_phase1_protocol_hex_v3.py |
| 0120C11C5BB2A1CE | 2026-10-20 10:50 | src/toolkit | review test gap D4/D5/D10: binomial closed-form 95 % oracle at default arguments, exact law of the seed-axis IQM, constants pinned to the preregistration text: test_phase1_protocol_hex_v3.py |
| 51B0BD2F0CF1D8D1 | 2026-10-20 11:05 | scripts/oracles | F-S4: float32 vs float64 neighbour graphs of both GNO directions (torch.cdist as neuraloperator 2.0.0 native_neighbor_search, cross-checked against the backend), minimal relative margin, float32 distance error near the radius: gino_radius_tie_survey.py |
| E8D9E5CDB1554287 | 2026-10-20 11:10 | spec | amendment 2026-10-20 float32 graph check (F-S4): 9 tie- and flip-free candidates, margin over float32 error, open owner questions; 2026-10-19 list marked superseded: GINO_ADAPTER_PHASE1_v2.md |
| 20D080BA9E8B14FC | 2026-10-20 11:10 | spec | D4 decision support corrected 2026-10-20 (F-S4, tie-free and flip-free; status DRAFT unchanged): PREREGISTRATION_PHASE1_v1.md |
| 101FC9F9B68FE738 | 2026-10-20 11:20 | src/toolkit | E3: decision reasons name the Pareto-frontier range next to the range of all measured points (behaviour unchanged): phase1_protocol_hex_v3.py |
| 06519E807F079D32 | 2026-10-20 11:20 | src/toolkit | E3 test with dominated points outside the frontier range: test_phase1_protocol_hex_v3.py |
| D87F420DA34BD810 | 2026-10-20 11:20 | spec | E3 amendment to section 5 (the frontier range counts, conservative reading): PHASE1_PROTOCOL_v1.md |
| 6071A853C6E66A0D | 2026-10-20 11:20 | spec | section 6 clarified: "measured range" is the Pareto-efficient part (status DRAFT unchanged): PREREGISTRATION_PHASE1_v1.md |
| 6DA63CDA3F9849A4 | 2026-10-20 12:10 | src/toolkit | Equalita R2: decide_test_set binds n_seeds == 5 and n_samples == 500, compares as Python numbers (NEP 50), requires low >= 0, reads the validated high once (TOCTOU): phase1_protocol_hex_v3.py |
| 287AAE9833753B0F | 2026-10-20 12:10 | src/toolkit | Equalita R2 forgers (seed/sample subsets, float32 label, negative low) + TOCTOU test; binding test on the preregistered 5x500 shape: test_phase1_protocol_hex_v3.py |
| 50C52B56667C09B5 | 2026-10-20 12:10 | spec | section 5 amendment: seed and sample counts bound, provenance not bound (#82), unverified "400 designs" replaced: PHASE1_PROTOCOL_v1.md |
| 094E1326D5CDD3FF | 2026-10-20 12:10 | spec | section 8: flip-free is machine-specific; (48, 2.75) no longer recommended, 8 candidates (status DRAFT unchanged): PREREGISTRATION_PHASE1_v1.md |
| 73874D088CF6EFFE | 2026-10-20 12:10 | spec | amendment: (48, 2.75) flips under 248 of 864 emulated float32 summation orders, only 8 candidates may be named: GINO_ADAPTER_PHASE1_v2.md |
| 06F964CF13846ACF | 2026-10-21 10:10 | src/toolkit | GPT-6 R2 pairing: paired_bootstrap_iqm pairs matrices only by equal sample ids (sample_ids, PairingError): phase1_protocol_hex_v3.py |
| 118E2C34FFA85A17 | 2026-10-21 10:10 | src/toolkit | pairing tests: shape-only, disjoint (triangle/torus), reordered and asserted ids refused; positive control bit-identical: test_phase1_protocol_hex_v3.py |
| 551410BA7A6495D3 | 2026-10-21 10:10 | spec | section 4 amendment: pairing by sample id, not by shape (API change): PHASE1_PROTOCOL_v1.md |
| 3E2AB0E0E7A66D67 | 2026-10-21 10:20 | src/toolkit | GPT-6 HEX-P1-01: decide_preregistered from raw 5x500 errors (registered seeds/ids/lattices, manifest digest, bootstrap inside, record SHA-256), verify_preregistered_decision; decide_test_set diagnostic; error matrices in C order: phase1_protocol_hex_v3.py |
| 1041F8991DB1A202 | 2026-10-21 10:20 | src/toolkit | HEX-P1-01 forger tests (dataclasses.replace on summary, object and serialised record, resealed digest), canonical order, registration refusals, claim boundary; memory-layout test: test_phase1_protocol_hex_v3.py |
| A6AE29206BE48805 | 2026-10-21 10:20 | spec | section 5 diagnostic helper, new section 5a decision-grade entry with claim boundary (unattested), C-order note (API change): PHASE1_PROTOCOL_v1.md |
| 13F4ECD979D37BA9 | 2026-10-21 10:26 | src/toolkit | GPT-6 HEX-P2-02 D4 tools: cdist_rounding_margin (order-independent float32 bound, Higham gamma_6) and radius_graph_stability (budget fixed beforehand, frozen-order branch, NaN fail-closed): phase1_protocol_hex_v3.py |
| 9A206F29217304F8 | 2026-10-21 10:26 | src/toolkit | HEX-P2-02 tests: closed forms, 48-order float32 emulation oracle (positive/negative control), committed survey oracle, verdict truth table: test_phase1_protocol_hex_v3.py |
| F7B392170B94C6C0 | 2026-10-21 10:30 | src/toolkit | diskriminierung DK-20261021T082910: grade check asserts instead of crashing with KeyError when the field is missing: test_phase1_protocol_hex_v3.py |
| A147F2A1B522E7D7 | 2026-10-21 10:26 | spec | new section 11: D4 float-order stability instruments (no threshold changed): PHASE1_PROTOCOL_v1.md |
| 08863B0165DEA61F | 2026-10-21 10:26 | spec | amendment 2026-10-21: float budget criterion; no tie-free candidate clears the order-independent bound; tie band and prereg unchanged: GINO_ADAPTER_PHASE1_v2.md |
| 9FC024E59280694C | 2026-10-21 12:12 | src/toolkit | GPT-6 HEXA-TIM-01: decide_preregistered requires exactly TimingProtocol().repeats (10) timed calls per sample, shape (10,) or (samples, 10), else DecisionInputError: phase1_protocol_hex_v3.py |
| 72878AD3048FBE56 | 2026-10-21 12:20 | src/toolkit | HEXA-TIM-01 tests: 1/9/11/20 flat and (5,9)/(5,11)/(10,1) refused, positive control (10,)/(1,10)/(5,10)/(10,10) unchanged and a refusal fails by assertion; bad-latency fixtures carry 10 calls: test_phase1_protocol_hex_v3.py |
| 954C50E9B4819382 | 2026-10-21 12:12 | spec | section 5a decision input: exactly 10 measured repeats per sample (HEXA-TIM-01); warm-ups not checkable from the numbers (open, attestation): PHASE1_PROTOCOL_v1.md |
| BA6302C071C61737 | 2026-10-21 13:23 | src/toolkit | Equalita R3 F1/F2/F4: decide_preregistered binds the baseline curve to the registered steps grid (7 points, steps and n in the record) and the run-manifest content the preregistration fixes (split ids in the train pool, test-set dataset digest, preregistration file digest, cuda False, float32, neuraloperator 2.0.0); radius_graph_stability refuses flips that contradict a cleared budget: phase1_protocol_hex_v3.py |
| BF40DC9C4A55ABCA | 2026-10-21 13:23 | src/toolkit | Equalita R3 F1/F2/F4/F8/F9 tests: steps-grid subsets refused (forger positive control on the diagnostic helper), manifest content forgeries refused with positive control, contradicted budget refused, latency median, baseline values bound in the record; fixture 7-point curve and real preregistration digest: test_phase1_protocol_hex_v3.py |
| CFC877FC7E21409E | 2026-10-21 13:23 | spec | section 5a: steps-grid binding and manifest content checks with the unchecked fields named; "no parameter accepts a summary" and "any violation raises" made exact (Equalita R3 F7); section 11 flips contradict the budget: PHASE1_PROTOCOL_v1.md |
| 8A51AEE6BFDDC84D | 2026-10-21 13:38 | src/toolkit | diskriminierung DK-20261021T112713: F9 record check and the unreadable-preregistration case assert instead of crashing (KeyError, FileNotFoundError): test_phase1_protocol_hex_v3.py |
| BE2D86527B4CEF34 | 2026-10-21 13:53 | src/toolkit | F1 self-check (same class one level up): baseline curve of 7 points must not repeat a time or an error; padding the {1, 64} subset to 7 by repetition was accepted as advantage at ef4e797: phase1_protocol_hex_v3.py |
| 07EF379B8F7A99F3 | 2026-10-21 13:53 | src/toolkit | F1 self-check tests: three padded subsets refused: test_phase1_protocol_hex_v3.py |
| A20139D11AA81C7D | 2026-10-21 13:53 | spec | section 5a: no time and no error of the baseline curve may repeat: PHASE1_PROTOCOL_v1.md |
| 9290C02717471FE6 | 2026-10-21 15:09 | src/toolkit | Equalita R4-F1: decide_preregistered takes baseline_curve (CostAccuracyPoint tuple, API break, float lists refused); each point checked by its own steps (registered order), n, domain, sample_count 500, timed_samples; record written from the points (baseline_points); CostAccuracyPoint gains domain; R4-F3 hardware amp False / autocast False; repeat-check comment narrowed to literal repetition (R4-F2): phase1_protocol_hex_v3.py |
| 9ED8181814ED71CD | 2026-10-21 15:25 | src/toolkit | R4-F1 self-check (same class one level up): one snapshot tuple(baseline_curve) serves every check and the record; a sequence yielding other points on a later pass had one set checked and another decided and recorded: phase1_protocol_hex_v3.py |
| B203D951C0A7C9E9 | 2026-10-21 15:25 | src/toolkit | R4-F1 self-check test: switching sequence (switch after pass 1, 2, 3) gives the registered record: test_phase1_protocol_hex_v3.py |
| F151A8913A587FCB | 2026-10-21 15:09 | src/toolkit | R4-F1 tests: Equalita's genuine foreign-grid and n=64 curves refused, registered genuine curve H0, every coordinate, genuine producer output, old form refused, relabel boundary; R4-F3 amp/autocast; R4-F6 pins (times-only/errors-only repeat, flips=1, neuraloperator 2.0.1, file_sha256 reason): test_phase1_protocol_hex_v3.py |
| 102B992AC5E4784D | 2026-10-21 15:09 | spec | section 2 domain/sample_count fields; section 5a baseline_curve coordinates, AMP, claim boundary (input identity, horizon, relabel, near-copies), API change R4-F1: PHASE1_PROTOCOL_v1.md |
| B203D951C0A7C9E9 | 2026-10-21 15:28 | src/toolkit | same bytes as the B203D951 line above, repeated at the end: that line was inserted above the F151A891 line, and the last line per file wins: test_phase1_protocol_hex_v3.py |
| 25404D5B9CBB99BD | 2026-10-21 16:27 | src/toolkit | Equalita R5-F1: CostAccuracyPoint carries kappa, t_final, task_config_sha256, rtol, warmup, repeats, timing_protocol_sha256, clock, checked against [D1], dt == t_final/steps, rtol 1e-12, TimingProtocol(), time.perf_counter; R5-F3 each field read once (_point_copy); R5-F4 plausibility; TimingProtocol.digest: phase1_protocol_hex_v3.py |
| 2920094CE912830A | 2026-10-21 16:27 | src/toolkit | R5 tests: fixture with registered settings (was dt=1/s), renamed coordinate test, settings cases, genuine producer with kappa/T/config/rtol/protocol/clock refused, plausibility, read-once forgers: test_phase1_protocol_hex_v3.py |
| 04B0E4D58E477B39 | 2026-10-21 16:27 | spec | section 2 eight new point fields; 5a read-once, plausibility, settings checks; claim boundary corrected (R5-F2) and machine/threads named; API/format change R5: PHASE1_PROTOCOL_v1.md |
| 3B2A811310E79A8C | 2026-10-21 16:35 | src/toolkit | ruff E501: one line of the read-once test wrapped (no test change): test_phase1_protocol_hex_v3.py |
| CD131B6A2788D847 | 2026-10-21 17:05 | spec | section 5a: horizon and timing protocol checked since R5-F1 (R6-F1 under-claim fixed); claim boundary names timed_samples (R6-F2): PHASE1_PROTOCOL_v1.md |
| 84025D8C33DB1A0D | 2026-10-23 21:30 | src/toolkit | HNT-R86-03 digest patterns end in \Z ($ matched before a final newline); HNT-R86-04 break_even_queries exact on the given binary64 values only where the float evaluation overflows, unchanged wherever it is finite (issue #82, cross-family GPT-6 R86/R87): phase1_protocol_hex_v3.py |
| 866DA6A9D59D8C5C | 2026-10-23 21:30 | src/toolkit | HNT-R86-03/-04 red-green tests with positive controls (TestDigestStringsAreWholeStrings, TestBreakEvenRange): test_phase1_protocol_hex_v3.py |
| CAB63FB4AD176CE4 | 2026-10-23 21:30 | spec | sections 6 and 7: break-even beyond the float range, whole-string hex digests (HNT-R86-03, HNT-R86-04): PHASE1_PROTOCOL_v1.md |
| 7D11588CFADF2F08 | 2026-10-23 21:30 | scripts | three phase1 mutants for HNT-R86-03, HNT-R86-04: mutation_probe.py |
| FA47B57A9149B922 | 2026-10-23 21:09 | src/toolkit | Codex #80 @426c97f: preregistered and diagnostic decisions accept gino.high == 0 (raw errors >= 0, section 5a; runtime rule compares, accuracy rule reports the baseline floor); result_digests values validated as 64-hex SHA-256: phase1_protocol_hex_v3.py |
| 90AF0387E26D66FA | 2026-10-23 21:09 | src/toolkit | Codex #80 @426c97f red-green tests (zero upper bound, all-zero error table, result digest values; 3/3 red on 426c97f, control green): test_phase1_protocol_hex_v3.py |
| 5E1B282AA3F4A50A | 2026-10-23 21:09 | spec | section 7 table: result_digests values are 64-hex SHA-256, each checked (Codex #80): PHASE1_PROTOCOL_v1.md |
## NTK trajectory (append-only, 2026-10-22)

> Pins for the bytes of this block. Prior rows remain lineage.

| E896604E9132568D | 2026-10-22 10:30 | src/toolkit | NTK_TRAJECTORY_v1, parameter-NTK trajectory over declared checkpoints (#60 item 2): ntk_trajectory_hex_v3.py |
| 8B563C31C72825C8 | 2026-10-22 10:30 | src/toolkit | NTK_TRAJECTORY_v1, parameter-NTK trajectory over declared checkpoints (#60 item 2): test_ntk_trajectory_hex_v3.py |
| A6B181F77BC0934E | 2026-10-22 10:30 | src/toolkit | NTK_TRAJECTORY_v1, parameter-NTK trajectory over declared checkpoints (#60 item 2): test_gino_adapter_hex_v3.py |
| 8263DCD792F2F5F9 | 2026-10-22 10:30 | spec | NTK_TRAJECTORY_v1, parameter-NTK trajectory over declared checkpoints (#60 item 2): NTK_TRAJECTORY_v1.md |
| 414905177898909A | 2026-10-22 10:30 | scripts | NTK_TRAJECTORY_v1, parameter-NTK trajectory over declared checkpoints (#60 item 2): mutation_probe.py |

## HNT-R25-01: repeated checkpoint states measured and marked (append-only, 2026-10-23)

> Cross-family GPT-6 R25 finding HNT-R25-01 (P2). Pins for the bytes of this block. Prior rows remain lineage.

| 93310C19D0AF6591 | 2026-10-23 00:54 | src/toolkit | HNT-R25-01, identical checkpoint bytes measured and marked, record check: ntk_trajectory_hex_v3.py |
| D2FDC9DF4288EEE0 | 2026-10-23 00:54 | src/toolkit | HNT-R25-01, identical checkpoint bytes measured and marked, record check: test_ntk_trajectory_hex_v3.py |
| D4F5115AFD45AB00 | 2026-10-23 01:05 | spec | HNT-R25-01, section 2.1 repeated states (v1 amended in draft): NTK_TRAJECTORY_v1.md |
| 0182F73BFE09A25A | 2026-10-23 01:05 | scripts | HNT-R25-01, duplicate-refusal mutant replaced by six marker/record-check mutants: mutation_probe.py |
| A6C32149CFED1484 | 2026-10-23 01:15 | src/toolkit | HNT-R25-01, explicit no-refusal assertion for identical bytes: test_ntk_trajectory_hex_v3.py |
| CF62A18BC40AECC3 | 2026-10-23 21:00 | src/toolkit | HNT-R85-01 load a private snapshot whose digest equals the preflight digest (closes a change between preflight and load, not a concurrent writer); HNT-R86-01 metadata that JSON would encode like another subject refused (data dict with __qualified_name__, non-str keys, depth > 64), bytes of bindable entries unchanged; HNT-R86-02 drift beyond binary64 is an error, representable overflow cases factored (cross-family GPT-6 R85-R87): ntk_trajectory_hex_v3.py |
| 627CF4807C1B598A | 2026-10-23 21:00 | src/toolkit | HNT-R85-01/R86-01/R86-02 red-green tests with positive controls (TestPreflightBinding, TestMetadataAliasing, TestDriftRange): test_ntk_trajectory_hex_v3.py |
| 71E6B0771978BF1D | 2026-10-23 21:00 | spec | sections 1, 2, 3: drift range, preflight snapshot binding with its concurrency limit, refused metadata aliases (HNT-R85-01, HNT-R86-01, HNT-R86-02): NTK_TRAJECTORY_v1.md |
| F233676EB66FE68E | 2026-10-23 21:00 | scripts | loader mutant retargeted to the snapshot; five mutants for HNT-R85-01, HNT-R86-01, HNT-R86-02: mutation_probe.py |
| 124ACF830D926C15 | 2026-10-23 21:01 | src/toolkit | Codex #83 @8761e55: drift combines mantissas and exponents (no intermediate overflow of m/scale), off-diagonal energy summed directly (no cancellation of weak coupling), private read-only basis and target copies (apply cannot rebind basis_sha256/target_sha256), _check_state also on the loaded snapshot: ntk_trajectory_hex_v3.py |
| 0C9886A887FD63A3 | 2026-10-23 21:01 | src/toolkit | Codex #83 @8761e55 red-green tests (TestCodexRound8761e55, TestDriftRange intermediate overflow; 5/5 red on 8761e55, positive controls green): test_ntk_trajectory_hex_v3.py |
| EDF2231E17D59E5D | 2026-10-23 21:21 | src/toolkit | Codex #80 @1aefb18: required hardware values carry substance (machine/dtype non-empty, threads int >= 1, cuda bool or non-empty version string): phase1_protocol_hex_v3.py |
| 793189AE84A1FFA9 | 2026-10-23 21:21 | src/toolkit | Codex #80 @1aefb18 test test_required_hardware_values_carry_substance (11/11 red on 1aefb18, control and 69 other tests green): test_phase1_protocol_hex_v3.py |
| 974D5C3F17FDAC2A | 2026-10-23 21:21 | scripts | merge of main (#83 NTK trajectory mutants) with the phase1 mutants of #80: union of both mutant lists: mutation_probe.py |
| 4992193EADF7E772 | 2026-10-23 22:06 | src/toolkit | R87-P2 (cross-family GPT-6 R87): metadata byte budget, canonical JSON <= 1 MiB exact, node (100 000) and str-character bounds refuse before encoding; valid entries keep their bytes: ntk_trajectory_hex_v3.py |
| 01088351D92A389B | 2026-10-23 22:06 | src/toolkit | R87-P2 tests TestMetadataBudget (without the pre-walk budget 4/4 red, without the exact byte bound 2/2 red, positive controls green): test_ntk_trajectory_hex_v3.py |
| 4559E24101585C53 | 2026-10-23 22:06 | spec | R87-P2: section 3 state_sha256 states the metadata size bounds: NTK_TRAJECTORY_v1.md |
| 254E2EACC702E452 | 2026-10-26 10:10 | src/toolkit | XF-R88-M2 / XF-R34 (cross-family GPT-6 R88, R34): a callable binds only under a name that leads back to it (sys.modules, static lookup, no import); the loaded copy must give back the checkpoint digest (load hooks/overrides refused); bindable entries keep their v1 bytes: ntk_trajectory_hex_v3.py |
| FF7A65AB490D4032 | 2026-10-26 10:09 | src/toolkit | XF-R88-M2 / XF-R34 tests TestCrossFamilyR88R98 (spoofed instance, renamed function/class/builtin, qualname/stored-name mismatch, load hook and override refused; genuine callables keep v1 bytes, harmless hook measured): test_ntk_trajectory_hex_v3.py |
| 6EBCACB95FC44EE1 | 2026-10-26 10:11 | spec | XF-R88-M2 / XF-R34: section 2 post-load binding, section 3 callables bind only under a name that reaches them, section 5 evidence: NTK_TRAJECTORY_v1.md |
| B876CCB31319F565 | 2026-10-26 10:11 | scripts | five mutants for XF-R88-M2 and XF-R34 (name resolution, qualname walk, name branch identity and qualname check, post-load digest): mutation_probe.py |
| 7767113BA535263E | 2026-10-26 10:21 | src/toolkit | positive controls of TestCrossFamilyR88R98 fail by assertion (self.fail) instead of an escaping refusal, so a guard that over-fires is a red test, not a crash: test_ntk_trajectory_hex_v3.py |
| 70F5C9EBBE232354 | 2026-10-26 10:28 | src/toolkit | XF-R34 applied to its own check: the loaded copy is read through its parameters and buffers (_loaded_digest), not through state_dict(), which model code can rewrite; a tensor key that is neither is refused: ntk_trajectory_hex_v3.py |
| D37C940D6F7068DF | 2026-10-26 10:28 | src/toolkit | XF-R34 tests: a state_dict() that hides a load-time change, a tensor key without parameter or buffer: test_ntk_trajectory_hex_v3.py |
| FC13DACF636BF129 | 2026-10-26 10:29 | spec | XF-R34: section 2 post-load binding reads parameters and buffers, states what it does not cover; section 5 evidence: NTK_TRAJECTORY_v1.md |
| D62226D620FF9384 | 2026-10-26 10:29 | scripts | XF-R34 mutants retargeted to _loaded_digest, plus the state_dict()-readback mutant: mutation_probe.py |
| F47264833DBB1EF0 | 2026-10-26 10:53 | src/toolkit | two blind tests sharpened to their guard's message (full mutation probe 2026-10-26: M62 dtype guard masked by the XF-R34 post-load check, M76 non-str key guard masked by the R87-P2 budget len(k) since 30e7ba2): test_ntk_trajectory_hex_v3.py |
| 150567E3334A524F | 2026-10-27 22:40 | src/toolkit | Gesamtbericht 2026-10-27: README Phase-0 table pinned to the bound record (HXB-01), engine inside the lint gate (HXB-09), unimportable test modules named instead of counted (HXB-03): test_hex_timestep_contract.py |
| 742CB02084DEBE0C | 2026-10-29 20:08 | scripts/oracles | in-repo created, D4/D5 decision support: GINO epoch cost on synthetic tensors (no T1 data, N=32 geometry, 8 grid configurations, warm-up + 3 measured epochs, median), latent neighbourhood sizes, machine description: gino_epoch_cost_synthetic.py |
| 7445EEF6CEB2333E | 2026-10-29 20:27 | scripts/oracles | warm-up is 10 untimed minibatches (--warmup-steps) instead of a full epoch, cosine T_max = measured epochs; measured protocol unchanged (3 epochs, median): gino_epoch_cost_synthetic.py |
| CBFB8212A575B7A3 | 2026-10-29 21:52 | spec | section 8 paragraph 2026-10-29 (approval candidate, no decision): radius table from the survey, D4 grid and epoch budget, D5 machine, margin/tie-band proposal, approval sentence; status line DRAFT unchanged: PREREGISTRATION_PHASE1_v1.md |
| 5D579BC2D5EA9355 | 2026-10-29 21:52 | src/toolkit | in-repo created: binds every number of the 2026-10-29 candidate paragraph to results/2026-10-20_gino_radius_tie_survey_float32-graphs.json and results/2026-10-29_gino_epoch_cost_synthetic.json, status line stays DRAFT: test_preregistration_candidate_hex_v3.py |
| 387D8D1FB3FF6C3F | 2026-10-29 21:54 | src/toolkit | self-check (same class one level up): the prose numbers taken from the cost JSON (timed epochs, warm-up steps, validation samples, n_modes 6/9) are bound too: test_preregistration_candidate_hex_v3.py |
| CC15C1D9E6CB2F29 | 2026-10-30 06:00 | src/toolkit | DDP runner coordination (spec/DDP_RUNNER_v1.md): ExactDistributedEvalSampler (no padding), DistributedRunContext with tensor-only collectives (rank-0-bound decision sums, sum/max status, all_gather, signature agreement, buffer sync from rank 0 after a name/dtype/shape check), run_agreed (a local error raises on every rank), exact-partition check, rank-0 agreement, exact RNG-state tensors for per-rank streams: ddp_hex_v3.py |
| C092E7BE51FE202C | 2026-10-30 05:46 | src/toolkit | DDP runner tests: no process group, in-process gloo world 1 (== single process bitwise), real 2-rank gloo job (== single-process run within 1e-12; resume bitwise incl. dropout, rank seeds, Python/NumPy streams, per-rank loader generators, BatchNorm; buffers equal and metric == rank 0's EMA model; fault-injected all-reduce rounding; every failure incl. errors before the forward, config/AMP differences, buffer shape mismatch, lying len() ends on both ranks): test_ddp_hex_v3.py |
| 92449A80BF4D4A35 | 2026-10-30 06:00 | src/toolkit | DDP integration (ROADMAP item, cross-family GPT-6 R89 P1), hardened after a self-review and two independent review rounds: agreed construction + config/effective-AMP digest, adapter must wrap the DDP model, batch preparation (with an OOM rescue that never raises) and data end agreed before the DDP forward, agreed step status, set_epoch, exact + deterministic validation partition on rank 0's buffers, float64 sufficient statistics bound to rank 0, agreed checkpoint save and resume (weights digest vs rank 0), per-rank RNG streams and loader generators across resume (CPU before restore), rank-0 run_id, per-rank failure dir, unwrapped module in checkpoints: runner_hex_v3.py |
| 0FDDB0CECBABFCB7 | 2026-10-30 06:01 | spec | new contract: the training runner under DistributedDataParallel (agreement per decision incl. before the forward, exact validation partition on one model, sufficient statistics, agreed construction/config/AMP/steps/checkpoints/resume, per-rank RNG and generators, the deliberate refusal of rank-dependent buffer shapes, limits): DDP_RUNNER_v1.md |
| 3551B6E08EF395F7 | 2026-10-30 05:46 | scripts | 35 mutants for the DDP runner (OOM rescue never raises, buffer signature with shape, OOM rescue while preparing, effective AMP digest, agreed preparation/data end, buffer sync, config digest, per-rank generators and Python/NumPy streams, rank-0-bound sums under fault injection, agreed step status, construction, reductions, partition and determinism checks, agreed save/resume, len fast fail, weights digest, run_id, adapter bypass, unwrapped checkpoint, rank failure dir, set_epoch, sampler padding): mutation_probe.py |
| B5879128202C31CD | 2026-10-30 05:49 | src/toolkit | restore_rng_states moves the torch and CUDA RNG states to the CPU before restoring them (torch.load(map_location=<cuda>) put them on the GPU, set_rng_state needs a CPU ByteTensor; DDP review round 2, CUDA path not run here): resume_utils_hex_v3.py |
| 6E6BE4EFE5D3D762 | 2026-10-30 06:47 | src/toolkit | issue #82: _finite_stat (means, medians, quantiles of finite data never inf; finite results unchanged bit for bit), optional manifest key worktree_dirty, break_even_at_equal_accuracy, docstring names the real dependencies and the crossed (pigeonhole) bootstrap; Codex review of #93: only non-finite entries replaced, break-even None for an upper bound of 0: phase1_protocol_hex_v3.py |
| 8A4FA0D12C2E6B22 | 2026-10-30 06:31 | src/toolkit | issue #82 residual tests (TestIssue82Residuals): huge finite values stay finite, ordinary values unchanged, dirty-tree slot, break-even binding, docs; 8 of 9 red against a19c992; Codex review of #93: only non-finite entries replaced, break-even None for an upper bound of 0: test_phase1_protocol_hex_v3.py |
| 22E73FB5EFDB59A8 | 2026-10-30 06:32 | spec | issue #82: bootstrap citation corrected to Owen's pigeonhole bootstrap (crossed design; Davison/Hinkley 3.8 is nested), worktree_dirty manifest slot, break_even_at_equal_accuracy, section 8 overflow-safe statistics; Codex review of #93: only non-finite entries replaced, break-even None for an upper bound of 0: PHASE1_PROTOCOL_v1.md |
| 9DAE1B40E6905762 | 2026-10-30 06:32 | scripts | 5 mutants for issue #82 (overflow fallback, its scaling, only non-finite entries replaced, worktree_dirty type check, break-even range): mutation_probe.py |
| DE109C9351C27E97 | 2026-10-30 07:12 | src/toolkit | mid-epoch resume (spec/MID_EPOCH_RESUME_v1.md): RunnerConfig.save_every_n_steps, _save_mid_epoch (per-rank epoch-start RNG/generator states, losses, grad norms, skips), _check_mid_epoch_record, fast-forward of the rebuilt iterator inside run_agreed, anomaly history in resume saves: runner_hex_v3.py |
| 15F19929E6BB24C4 | 2026-10-30 06:54 | src/toolkit | new: mid-epoch resume tests (interrupted == uninterrupted bitwise with and without a loader generator, with 2 workers and worker-RNG noise, dropout and Python/NumPy streams; positive control without the record; shrunk loader; record validation): test_mid_epoch_resume_hex_v3.py |
| 4C7CFA6B255D44B2 | 2026-10-30 06:54 | src/toolkit | 2-rank mid-epoch resume scenario (BatchNorm + dropout + rank seeds, crash inside epoch 1, bitwise equal weights, buffers and reports): test_ddp_hex_v3.py |
| B90024277A7005D6 | 2026-10-30 06:54 | spec | new contract: resume the training runner inside an epoch (record, fast-forward, limits): MID_EPOCH_RESUME_v1.md |
| DEE62F48A82B272D | 2026-10-30 06:54 | scripts | 8 mutants for mid-epoch resume (RNG at the interruption, epoch-start RNG and generators, partial sums, anomaly history, fast-forward, record checks): mutation_probe.py |
| 3C3A57CAA4EE623C | 2026-10-30 07:37 | src/toolkit | review of #94: persistent_workers=True refused for mid-epoch saves and resumes (the fresh iterator redraws the worker base seed: sample order not reproduced), train loader shape [batches, batch size, dataset length] in the mid-epoch record and checked on resume, every rank's persistent buffers in the record under broadcast_buffers=False and copied back per rank, every rank's anomaly history in rank_rng_states: runner_hex_v3.py |
| 5971A08863F43AF8 | 2026-10-30 07:37 | src/toolkit | review of #94: persistent workers refused (and the torch behaviour that makes them break the replay pinned), changed loader refused (batch size 1/4, 12 and 2 samples), unsized stream shrink caught by the fast-forward, NaN skip before the save carried, record train_loader/rank_buffers checks: test_mid_epoch_resume_hex_v3.py |
| 98D5070CCD9B4044 | 2026-10-30 07:37 | src/toolkit | review of #94: 2-rank scenarios mid_epoch_rank_buffers (broadcast_buffers=False, a buffer the training forward reads) and resume_other_position_on_rank1, per-rank anomaly history compared, world-1 check of the rank buffers against the model: test_ddp_hex_v3.py |
| E4F4278D55B5D586 | 2026-10-30 07:37 | spec | review of #94: record fields train_loader and rank_buffers, buffers under broadcast_buffers=True/False, anomaly history in every resume save, loader shape refused, persistent workers refused (the earlier claim that the order is still reproduced was wrong), non-persistent buffers as a limit: MID_EPOCH_RESUME_v1.md |
| 766A62FDED5DF1CA | 2026-10-30 07:37 | spec | section 6: every rank's anomaly history in rank_rng_states, mid-epoch position in the resume agreement: DDP_RUNNER_v1.md |
| 07D944443E18380F | 2026-10-30 07:37 | scripts | 9 mutants for the review of #94 (persistent-worker refusal at construction and resume, skip count carried, loader shape check, rank buffers recorded/restored/checked, per-rank anomaly history, agreed mid-epoch position): mutation_probe.py |
| EF2061C550E97A29 | 2026-10-30 07:43 | src/toolkit | Codex #94: _loader_generators also collects a generator owned only by the sampler or by the batch sampler's sampler (each object once; RandomSampler(ds, generator=g) was missing from the epoch-start state, the fast-forward replayed the first epoch's permutation), a mid-epoch record with other generator names is refused: runner_hex_v3.py |
| B3EB0A24A433D854 | 2026-10-30 07:43 | src/toolkit | Codex #94: interrupted == uninterrupted with a sampler-owned generator (sampler, batch sampler, batch_size=None), other loader generators refused: test_mid_epoch_resume_hex_v3.py |
| A42E29CBFBBC77E7 | 2026-10-30 07:43 | spec | Codex #94: sampler-owned generators in the epoch-start state, generator names checked on resume: MID_EPOCH_RESUME_v1.md |
| 969105B0E81E45BE | 2026-10-30 07:43 | scripts | 4 mutants for Codex #94 (sampler and batch-sampler generators, each object once, generator names checked): mutation_probe.py |
| 5A8048363413493F | 2026-11-02 01:10 | src/toolkit | NR-03 / NR-R8-03: best.pt pinned by checkpoint_generation.json (sha256+size+run_id+generation_id), restore reads it once via one FD and deserialises only verified bytes: checkpoint_integration_hex_v3.py |
| 6B4360909CF8147E | 2026-11-02 01:10 | src/toolkit | NR-03: TestBestGenerationPin (swap same length, foreign run, pinned foreign payload, unpinned, legacy, extra/duplicate fields, symlink, budget, interrupted writes, newer better best): test_checkpoint_integration_hex_v3.py |
| F50A3EB689086607 | 2026-11-02 01:10 | scripts | NR-03: best-restore mutants retargeted, 4 pin mutants added: mutation_probe.py |
| D6D405575242AF63 | 2026-11-02 12:30 | src/toolkit | Codex P2 on #96 (39e377b): pinned-read OSError (EIO from lstat/fstat/read) becomes the controlled reason best_checkpoint_unreadable instead of aborting load_resume: checkpoint_integration_hex_v3.py |
| EFDB227B5AAD9159 | 2026-11-02 12:30 | src/toolkit | Codex P2 on #96: test_io_error_while_reading_best_is_a_controlled_refusal (EIO on os.read / os.fstat of best.pt): test_checkpoint_integration_hex_v3.py |
| B532B579CA04220A | 2026-11-02 12:45 | src/toolkit | Codex P2 on #96: the EIO test reports an escaping exception as an assertion failure (classifiable red): test_checkpoint_integration_hex_v3.py |
| 357170CF61A65339 | 2026-11-02 13:40 | src/toolkit | Codex P2 on #96: RecursionError from a deeply nested manifest is a refusal; pinned read opens O_NONBLOCK so a swapped-in FIFO reaches the fstat check: checkpoint_integration_hex_v3.py |
| A306151B2ED6C10E | 2026-11-02 13:40 | src/toolkit | Codex P2 on #96: nested-manifest, O_NONBLOCK flag and POSIX FIFO swap tests: test_checkpoint_integration_hex_v3.py |
| 3BC8E98CA69C0355 | 2026-11-02 22:54 | src/toolkit | DDP v1.1 (spec/DDP_RUNNER_v1.md 3.6): an error after the gradient all-reduce (clipping, optimizer/scaler step, EMA update) is held (OOM rescued first) and raised on every rank at the next agreement point (_agreed_next third count, _save_mid_epoch flag before any gather/write): runner_hex_v3.py |
| 217A520E8E7B270E | 2026-11-02 22:54 | src/toolkit | DDP v1.1: post-step error scenarios (optimizer step in an epoch's last step, before a mid-epoch save, EMA update on rank 0), world-1 held-error/OOM tests, 3-rank gloo job (uneven validation 2/2/1, equality with batch 6): test_ddp_hex_v3.py |
| 00FFAEC9F548C084 | 2026-11-02 22:54 | spec | DDP v1.1: section 3.6 errors after backward agreed, 3-rank evidence, stale mid-epoch limit line corrected: DDP_RUNNER_v1.md |
| 5A7072CD54ACF1F3 | 2026-11-02 22:54 | scripts | DDP v1.1: 4 mutants for the held post-step error, 2 mutation sites re-indented: mutation_probe.py |
| 21FDBD6375F45860 | 2026-11-03 00:01 | src/toolkit | Review of #97: failed_ranks (one-hot all-reduce on the error path), raise_agreed_failure (names the failing ranks on every rank, logs + notes the own exception), keeping (own exception survives a failed agreement collective); run_agreed uses both: ddp_hex_v3.py |
| 468115A0C8F02214 | 2026-11-03 00:01 | src/toolkit | Review of #97: GradScaler.unscale_ inside the held region; held error logged at hold time; prepare/forward/held-step agreements via raise_agreed_failure + keeping: runner_hex_v3.py |
| AC9470E46A9AE093 | 2026-11-03 00:01 | src/toolkit | Review of #97: named failing rank (2 and 3 ranks, own-error note), unscale_ held, own error survives a failed agreement (context and runner), failed_ranks, failing-rank log: test_ddp_hex_v3.py |
| F6DA236D949BE8F1 | 2026-11-03 00:01 | spec | Review of #97: unscale_ in section 3.6, named failing ranks + logging + keeping in section 5, error-path cost in section 7, review-round evidence: DDP_RUNNER_v1.md |
| C752C6BFBA019ED6 | 2026-11-03 00:01 | scripts | Review of #97: 5 mutants (one-hot index, keeping, two error logs, unscale_ outside the held region), 5 sites moved: mutation_probe.py |
| 94F76C48EA26903E | 2026-11-03 00:31 | src/toolkit | Codex P2 on #97 (d2e7e9e): raise_agreed_failure logs the own exception first and runs failed_ranks under keeping(error), so a peer lost during rank identification no longer replaces the root cause: ddp_hex_v3.py |
| 805E93768F3A9B4C | 2026-11-03 00:31 | src/toolkit | Codex P2 on #97: test_own_error_survives_a_failed_rank_identification: test_ddp_hex_v3.py |
| D7E544EC73C1A3D7 | 2026-11-03 00:31 | spec | Codex P2 on #97: failed_ranks under keeping, log before identification: DDP_RUNNER_v1.md |
| 67919D764E90C5A7 | 2026-11-03 00:31 | scripts | Codex P2 on #97: mutant for the rank identification outside keeping: mutation_probe.py |
| 32A70EB09FF0774C | 2026-11-04 19:40 | scripts | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): extract_pr91_source_evidence_v1.py |
| B416626B5B2BA1C6 | 2026-11-04 19:40 | scripts | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): harden_r4_synthetic_oracle.py |
| 479C3F8981ADC25D | 2026-11-04 19:40 | scripts | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): patch_synthetic_cost_oracle_v1.py |
| 5437414434BD9FA9 | 2026-11-04 19:40 | scripts | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); git archive per call with core.autocrlf=false, core.eol=lf (the real commit failed otherwise under autocrlf=true): prepare_phase1_synthetic_r4.py |
| AC814CB823184102 | 2026-11-04 19:40 | scripts | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): verify_prepared_snapshot_r4.py |
| FA9AFD32B1041EC6 | 2026-11-04 19:40 | scripts | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); report written with exclusive create: verify_r5_full_snapshot.py |
| 95539C88234C052C | 2026-11-04 19:40 | spec | cross-family GPT-6 R5 delivery, unchanged except line endings: PHASE1_R4_PROBE_SNAPSHOT_v1.md |
| 37D1E7A991FEF8A4 | 2026-11-04 19:40 | spec | cross-family GPT-6 R5 delivery; line-ending rule and in-repo binding added: PHASE1_R5_FULL_TREE_INTEGRITY_CONTRACT.md |
| F9519F2AA556294E | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): phase1_envelope_hex_v3.py |
| B879B69C8B84A5A1 | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); contract validates rows through audit_cost first (malformed rows EvidenceError, not TypeError/KeyError): preapproval_budget_hex_v3.py |
| 819008DAB833017F | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): test_extract_pr91_source_evidence_v1.py |
| 8F13ED7879D833A9 | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): test_patch_synthetic_cost_oracle_v1.py |
| 2F7AD9CC6EAF8B24 | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); fixture path moved into src/toolkit: test_phase1_envelope_hex_v3.py |
| 214BEE91F0FDBC28 | 2026-11-04 19:41 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); pins from the commit instead of the working file, symlink test skips visibly without the privilege: test_phase1_r4_preparation.py |
| C5F9D957F339194D | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter): test_preapproval_budget_hex_v3.py |
| 052CBCD66B4773AA | 2026-11-04 19:41 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); refusal pattern also accepts the audit's duplicate message: test_preapproval_pr91_contract_v2.py |
| F47C6AE043B12E3E | 2026-11-04 19:41 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); symlink test skips visibly without the privilege: test_r5_full_snapshot.py |
| 3D7643D7C3ABB12D | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery (2026-11-04_HexaNTK_R5_NeuralOperator_Reaudit_Hardening_GPT6.zip sha256 1886d212), reviewed and ported, formatted to the lint gate (AST unchanged by the formatter); step() now from the real oracle at the pinned blob instead of a hand-written sample: test_r5_torch_guard_semantics.py |
| 91218AE88A915E9A | 2026-11-04 19:41 | src/toolkit | in-repo created: autocrlf and export-ignore on fabricated repositories, malformed contract rows, real PR #91 commit replay where its object exists (skip visible otherwise): test_r5_real_pr91_replay.py |
| 8CE61994EB07225F | 2026-11-04 19:40 | src/toolkit | cross-family GPT-6 R5 delivery: test fixture of transcribed values, NOT source evidence; pinned source is results/2026-10-29_gino_epoch_cost_synthetic.json: TRANSCRIBED_VALUES_TEST_FIXTURE_NOT_SOURCE.json |
| 129A727AC871AFBE | 2026-11-04 19:44 | src/toolkit | R5 port: signature wrapped for the lint gate: test_preapproval_pr91_contract_v2.py |
| 18530AFC692BCD13 | 2026-11-04 19:48 | scripts | git replace swapped the pinned commit behind its name and the check passed (test red before): every Git read with --no-replace-objects: extract_pr91_source_evidence_v1.py |
| AFFAB09252BD23BF | 2026-11-04 19:48 | scripts | git replace swapped the pinned commit behind its name and the check passed (test red before): every Git read with --no-replace-objects: prepare_phase1_synthetic_r4.py |
| D42E9A6766DDFD09 | 2026-11-04 19:48 | scripts | git replace swapped the pinned commit behind its name and the check passed (test red before): every Git read with --no-replace-objects: verify_r5_full_snapshot.py |
| C61A09F83E73D0D0 | 2026-11-04 19:48 | spec | replace-ref rule and the object-store limit added: PHASE1_R5_FULL_TREE_INTEGRITY_CONTRACT.md |
| D2045FE19281874C | 2026-11-04 19:48 | src/toolkit | TestReplaceRefsAreIgnored: test_r5_real_pr91_replay.py |
| C9F0E68929F0564A | 2026-11-04 19:52 | scripts | line wrapped for the lint gate: extract_pr91_source_evidence_v1.py |
| 029E8063D3C78923 | 2026-11-04 19:52 | scripts | line wrapped for the lint gate: verify_r5_full_snapshot.py |
| A68D1557620E1BCD | 2026-11-04 19:58 | src/toolkit | an escaping exception reports as assertion failure (classifiable red): test_r5_real_pr91_replay.py |
| EB97860E06F04A0D | 2026-11-04 19:58 | spec | budget tools read the snapshot files under autocrlf: PHASE1_R5_FULL_TREE_INTEGRITY_CONTRACT.md |
| 5142B2A6F0437F3E | 2026-11-04 20:30 | scripts | evidence reads refuse non-regular files without blocking (Codex P2 on 24f9575, FIFO): verify_prepared_snapshot_r4.py |
| E457F7DDA0698BC6 | 2026-11-04 20:30 | src/toolkit | FIFO as manifest rejected without hanging; regular file control: test_r5_full_snapshot.py |
| 851F1F0A415B0505 | 2026-11-05 18:41 | src/toolkit | D-T1-2 (Gesamtbericht 2026-11-05): nested_node_index, node (i, j) of N is (k i, k j) of k N for k a power of two, bitwise coordinates checked, read-only, lattice contract: hex_fv_solver_hex_v3.py |
| C7E6659401A6CCC2 | 2026-11-05 18:41 | src/toolkit | D-T1-2: baseline_cost_accuracy_curve refinements/coefficients (solve on k N, injection timed, input identity checked), CostAccuracyPoint.n_solve, decision bound to _REGISTERED_REFINEMENTS = (1,), PROPOSED_REFINEMENTS; D-T1-1: exact_linear_map, LinearComparatorPoint, linear_comparator_point (leakage guard before timing): phase1_protocol_hex_v3.py |
| AA4444C31E45E7F2 | 2026-11-05 18:41 | src/toolkit | D-T1-1: PODRidgeBaseline.factors() (L, R) with matrix() = L @ R bitwise, for the timed comparator: linear_baseline_hex_v3.py |
| E6BBAFBE77E742EE | 2026-11-05 18:41 | src/toolkit | D-T1-2: TestNestedNodeIndex (bitwise nesting k = 1..8 on both domains, injection metamorphic, k-step neighbour walk, refusals): test_hex_fv_solver_hex_v3.py |
| 32F25825A32BBFFB | 2026-11-05 18:41 | src/toolkit | D-T1-2/D-T1-1: TestRefinedBaselineCurve (incl. fail-fast before any solve, kills M163), TestRefinedCurveInTheDecision, TestExactLinearMap, TestLinearComparatorPoint; _curve_points carries n_solve: test_phase1_protocol_hex_v3.py |
| 768599130E43F747 | 2026-11-05 18:41 | src/toolkit | D-T1-1: test_factors_are_the_matrix: test_linear_baseline_hex_v3.py |
| 5C7C18918AE3F971 | 2026-11-05 18:41 | spec | amendment 2026-11-05: section 2a spatial refinement (D-T1-2), section 2b linear comparator (D-T1-1), section 5a n_solve check, format change n_solve: PHASE1_PROTOCOL_v1.md |
| 0EB27CE89FB74E09 | 2026-11-05 18:41 | spec | amendment 2026-11-05: section 2 nesting (nested_node_index, bitwise coordinates for k a power of two): HEX_FV_SOLVER_v1.md |
| FFCF4CD04A0F6A80 | 2026-11-05 18:41 | scripts | D-T1-2/D-T1-1: 9 mutants (power-of-two check in solver and protocol, nested scaling, input identity, injection, n_solve binding, oracle rank refusal, leakage guard, factors transpose): mutation_probe.py |
| 1C971B56C61E914A | 2026-11-05 18:41 | scripts/oracles | D-T1-2/D-T1-1 decision support: CN curves k = 1, 2, 4 and the exact linear map on pilot ids 900100..900149, frontiers, decision map of hypothetical outcomes, no model: t1_baseline_refinement_pilot.py |
| 7F9D6EBE7113AE1D | 2026-11-05 19:21 | src/toolkit | D-T1-2 second round: prolongate_linear (P1 interpolant on the nested triangulation, Dirichlet 0, iterated halvings; bitwise equal to an independent parity oracle, second order), the fair prolongation of the refined baseline: hex_fv_solver_hex_v3.py |
| 29377A63F4961739 | 2026-11-05 19:21 | src/toolkit | D-T1-2 second round: prolongation='linear' (timed, fair) | 'exact' (oracle, untimed) per sample, richardson=True pairs (4 u_2k - u_k)/3 in one timed call, CostAccuracyPoint.prolongation/scheme, decision binds scheme cn and prolongation (none for k = 1, registered 'linear' beyond), provenance lists: phase1_protocol_hex_v3.py |
| 48B628F8F3668EB2 | 2026-11-05 19:21 | src/toolkit | TestProlongateLinear: parity oracle bitwise, nested values kept, k = 4 iterated, second order, boundary edges to zero, refusals: test_hex_fv_solver_hex_v3.py |
| 1B37646C3084A50E | 2026-11-05 19:21 | src/toolkit | TestFairRefinementAndRichardson (oracle never worse than fair, fair not second order, Richardson gains for the oracle only, combination and CG sums, one timed call), scheme/prolongation binding, helper fields: test_phase1_protocol_hex_v3.py |
| 76003675F905CC70 | 2026-11-05 19:21 | scripts | second round: two sites moved (exact-input identity, injection); 6 new mutants (midpoint rule, boundary value, Richardson formula, k = 1 label, scheme and prolongation binding): mutation_probe.py |
| 3217627374E1ABCB | 2026-11-05 19:21 | scripts/oracles | v2: CLI (--threads pins BLAS/torch before numpy, --samples, --timed-samples, --eval-n, --domains, --prolongations, --refinements, --no-richardson), fair vs oracle curves with Richardson, linear prolongation error budget and order, frontiers/floors/gains, decision maps, checks: t1_baseline_refinement_pilot.py |
| DBB5227E47105266 | 2026-11-05 19:25 | spec | second round 2026-11-05: section 2a rewritten (prolongation linear = fair, timed | exact = oracle, untimed; Richardson in h reported only; what the measurement shows; decision binds scheme and prolongation), 5a and format note extended: PHASE1_PROTOCOL_v1.md |
| 4D9E629CD22FE1C9 | 2026-11-05 19:25 | spec | second round 2026-11-05: section 2 prolongation (prolongate_linear, P1 interpolant, boundary 0, iterated halvings, parity oracle, second order): HEX_FV_SOLVER_v1.md |
| 1A3E055202FA07F1 | 2026-11-05 20:11 | spec | second round: pilot r2 evidence named per domain (one run per domain after a container restart killed the joint run): PHASE1_PROTOCOL_v1.md |
| 25BE2979E53B8B72 | 2026-11-09 08:55 | src/toolkit | DDP v1.2 / NTK-R5-NR03 (spec/DDP_RUNNER_v1.md 3.7): a non-finite total gradient norm skips optimizer step and EMA update (FailureSignature NaN_or_Inf_Grad, capsule with pre-update weights), NonFiniteParameterError after a step that leaves a NaN/Inf parameter, split skip decision across ranks raises DistributedContractError at the agreement points (fourth count in _agreed_next, second before the mid-epoch save): runner_hex_v3.py |
| 65C582F9034C4898 | 2026-11-09 08:55 | src/toolkit | DDP v1.2: TestNonFiniteGradient (NaN and Inf gradient with finite loss, one bad step among good ones, mid-epoch saves, overflowing optimizer stops before any checkpoint): test_runner_hex_v3.py |
| B87F8A3FBD9B7B64 | 2026-11-09 08:55 | src/toolkit | DDP v1.2: 2- and 3-rank scenarios nan_grad_on_rank1 (skipped on every rank, weights finite and equal) and grad_skip_split_rank1 (+ before a mid-epoch save on 2 ranks: DistributedContractError on every rank, no checkpoint); the 2-rank mid-save case is bound to the suite, so a desynchronised job cannot skip it: test_ddp_hex_v3.py |
| 15958D2FB5662766 | 2026-11-09 08:55 | spec | v1.2: section 3.7 non-finite gradient skipped / non-finite parameter stops the run / all-or-none skip checked at the agreement points, per-step cost in section 7, v1.2 evidence in section 8: DDP_RUNNER_v1.md |
| C1022F35EAD3282A | 2026-11-09 08:55 | scripts | DDP v1.2: 7 mutants (grad-norm skip, parameter check, failure record, pending flag, split check, both agreement sites): mutation_probe.py |
| FE899FE1265C486F | 2026-11-09 11:03 | src/toolkit | DDP v1.2 second round (self-review of 1f06120): GradScaler skip detected by the scale backoff skips the EMA update and counts as skipped (no capsule), exact overflow-free parameter check via torch._foreach_norm(inf) per (device, dtype), RunnerConfig.check_finite_params opt-out, _record_skipped_update, a disabled GradScaler takes the no-scaler path: runner_hex_v3.py |
| 9E185E3C01686262 | 2026-11-09 11:03 | src/toolkit | DDP v1.2 second round: CPU GradScaler skip (EMA n_averaged, scale backoff, no FailureSignature), growth positive control (bitwise equal to unscaled), overflowing norm of finite gradients, parameter-check edges (3e38/1e308/empty/mixed dtype), opt-out and bool check, disabled GradScaler: test_runner_hex_v3.py |
| C942ACFA35187BDF | 2026-11-09 11:03 | src/toolkit | DDP v1.2 second round: interrupted == uninterrupted across a gradient skip (finite loss, NaN gradient at step 5): test_mid_epoch_resume_hex_v3.py |
| 8FB6E6F7528BE55A | 2026-11-09 11:03 | spec | v1.2 second round: section 3.7 GradScaler skip, norm overflow of finite gradients, exact parameter check + measured cost + opt-out; evidence; open limit on endless skips: DDP_RUNNER_v1.md |
| 4CD335CFB9902C24 | 2026-11-09 11:03 | scripts | DDP v1.2 second round: 6 mutants (scale-backoff test removed / turned into !=, empty-tensor filter, inf-norm order, opt-out, is_enabled guard), parameter-check mutant retargeted (was INVALID after the opt-out): mutation_probe.py |
| 229094BAE9B32502 | 2026-11-09 16:05 | src/toolkit | DDP v1.2 third round (independent review of cc9f73a): the record of a skipped update (capsule + FailureSignature) runs in the held region under DDP (HX102-01); with an active GradScaler a non-finite norm unscale_ did not see (fp32 overflow of finite gradients HX102-02, zero scale HX102-04) skips scaler.step, only a scale backoff is routine (no capsule): runner_hex_v3.py |
| 6B137A58ADB427E4 | 2026-11-09 16:05 | src/toolkit | DDP v1.2 third round: OSError recording a skipped update is held (world 1) and agreed in a real 2-rank gloo scenario skip_record_error_rank1 (rank 1 OSError with the agreed note, rank 0 PeerRankError, no checkpoint): test_ddp_hex_v3.py |
| B4E3ABF25837615A | 2026-11-09 16:05 | src/toolkit | DDP v1.2 third round: CPU GradScaler with an overflowing norm of finite gradients (skipped, capsule, scale unchanged, EMA n_averaged 1) and a zero loss scale (every step skipped, weights unchanged): test_runner_hex_v3.py |
| B89BC35A93B8CFD1 | 2026-11-09 16:05 | spec | v1.2 third round: section 3.6 skip record in the held region, section 3.7 GradScaler skip on a non-finite norm unscale_ did not see (overflow, zero scale): DDP_RUNNER_v1.md |
| 98DBDE5E3A1A5DF0 | 2026-11-09 16:40 | scripts | DDP v1.2 third round: mutants retargeted to the new skip code (record under not stepped, backoff assignment x2) + 3 new (take = True, capsule switch on _scaler_active, OSError escaping the held region); the 6 HX102 mutants killed, all 176 sites found exactly once: mutation_probe.py |
| 8465DF533E7549F4 | 2026-11-09 15:40 | src/toolkit | check of 3ba3835: the round-2b is_enabled() guard (_scaler_active) removed, redundant since HX102-02 (equivalent mutant M167 survived the full probe): runner_hex_v3.py |
| 9E17D53308A665E6 | 2026-11-09 15:40 | spec | check of 3ba3835: guard redundancy noted in 3.7, HX102-02/-04 premise verified on torch 2.6.0: DDP_RUNNER_v1.md |
| 769E6B911AE334E2 | 2026-11-09 15:40 | scripts | check of 3ba3835: equivalent is_enabled() mutant removed (175 mutants): mutation_probe.py |
| ED38B7D029A20DA6 | 2026-11-09 18:10 | src/toolkit | DDP v1.2 third round HX102-03 (owner decision E1109-06a): RunnerConfig.max_consecutive_skips (default 50, 0 = off), ConsecutiveSkipsError + FailureSignature Consecutive_Skips_Exceeded at the N-th skip in a row, routine backoff to a positive scale not counted, reset on a healthy step, count in both resume checkpoints and restored, held and agreed under DDP: runner_hex_v3.py |
| 0B38E5E41D75D28C | 2026-11-09 18:10 | src/toolkit | DDP v1.2 third round HX102-03: TestConsecutiveSkips (exact N, reset, loss skips, 0 = off, routine backoff vs zero scale vs backoff to 0, mid-epoch and epoch-boundary resume, config and checkpoint values): test_runner_hex_v3.py |
| 24B4C961C434EE10 | 2026-11-09 18:10 | src/toolkit | DDP v1.2 third round HX102-03: 2-rank gloo scenarios skip_limit_both (both ranks raise their own ConsecutiveSkipsError) and skip_limit_desync_rank1 (rank 1 its error, rank 0 PeerRankError, no hang): test_ddp_hex_v3.py |
| 8519FE06DDEF7F94 | 2026-11-09 18:10 | spec | v1.2 third round HX102-03: section 3.7 limit on skips in a row (counting rule, reset, resume, DDP agreement), section 8 endless skips closed with the remaining backoff gap: DDP_RUNNER_v1.md |
| 7DF07A7EBB8BF875 | 2026-11-09 18:10 | scripts | DDP v1.2 third round HX102-03: 12 mutants (reset, limit edge x2, both skip paths x3, backoff exemption x2, restore, both saves, DDP hold); HX102-01 mutant site moved; 13 selected mutants killed, all 188 sites found exactly once: mutation_probe.py |
| 84C05F23979E704D | 2026-11-09 19:40 | src/toolkit | HX102-03 rebased onto 40ff255 (is_enabled() guard removed there): skip-limit code unchanged, scaler branch now `self.grad_scaler is not None`: runner_hex_v3.py |
| F196132128B5E79E | 2026-11-09 19:40 | spec | HX102-03 rebased onto 40ff255: 3.7 skip-limit text plus the torch 2.6.0 verification note of 40ff255: DDP_RUNNER_v1.md |
| 4DE74DB953752FD3 | 2026-11-09 19:40 | scripts | HX102-03 rebased onto 40ff255: equivalent is_enabled() mutant stays removed; _scaler_backoff mutant replacement no longer calls the removed _scaler_active() (it died of an AttributeError, not of a test); full probe 186/187 on Windows, M02 POSIX-only: mutation_probe.py |
| 6A1305DB5129AFDC | 2026-11-10 09:50 | src/toolkit | HNTK-98-01 (cross-family review 2026-11-06): LinearComparatorPoint.role from COMPARATOR_ROLES (oracle_upper_bound / learned_from_train_split); comparator_split_probe, the end-to-end metamorphic split probe of section 2c (split_disjoint fail closed before any fit, id/row leak refused, ids not in the fit bitwise, refit bitwise, training order within tolerance, targets not in the prediction, samples independent, point bound, optional reference recovery), read through _linear_comparator_run (predictions of the timed call, read-only): phase1_protocol_hex_v3.py |
| F6997B8F6F5926C8 | 2026-11-10 09:50 | src/toolkit | HNTK-98-01: TestComparatorSplitProbe (clean split passes, shared id / row / signed-zero row refused with no fit, negative controls: bypassed guard, ids in the fit, targets in the prediction, two cross-sample couplings, tolerances, validation); role asserted in TestLinearComparatorPoint: test_phase1_protocol_hex_v3.py |
| 06EF108A80B6DC36 | 2026-11-10 09:50 | spec | amendment 2026-11-10: section 2c end-to-end split probe of the fitted comparator and the role label (HNTK-98-01), role named in the 2b field list: PHASE1_PROTOCOL_v1.md |
| 71EF032311D61159 | 2026-11-10 09:50 | scripts | merge of main 22e6308 into the #98 line (DDP v1.2 mutants + D-T1 mutants) plus 8 HNTK-98-01 mutants (role label, both split preconditions, relabel relation, target relation, both halves of the independence relation, read-only predictions): mutation_probe.py |
| 1196B26391CD2558 | 2026-11-10 11:30 | src/toolkit | DDP v1.3: post-resume agreement over every shared state (weights, optimizer, scheduler, GradScaler, EMA; one 160-byte broadcast + one 5-element all-reduce, components named), canonical exact `_state_digest`; red on 22e6308 (equal weights, other momentum/scale/EMA ran to the end with diverging weights): runner_hex_v3.py |
| 872994B4597D1270 | 2026-11-10 11:30 | src/toolkit | DDP v1.3: 2-rank gloo scenarios for another optimizer/GradScaler/EMA state on rank 1 (+ positive control), AMP under DDP with a CPU GradScaler (equivalence to single process, NaN-gradient backoff on both ranks), TestResumeStateDigest: test_ddp_hex_v3.py |
| 9CBCAEE4D5D22C3F | 2026-11-10 11:30 | scripts | DDP v1.3: 8 new mutants (optimizer/GradScaler/EMA component off, stop off, float exact, sorted keys, type name not repr, tensor dtype/shape); stale weights-check mutant retargeted to the `model weights` component; bool-branch candidate equivalent, not added: mutation_probe.py |
| 62978A939B38F022 | 2026-11-10 11:30 | spec | v1.3: section 6 resume agreement over every shared state; section 8 AMP under DDP (CPU GradScaler, 2 gloo ranks) partly covered: DDP_RUNNER_v1.md |
| 95940B6A82672528 | 2026-11-10 13:00 | src/toolkit | DDP v1.3 review round: the shared-state agreement also at construction (`_agree_shared_state("initial")`; red on 5c9d753: another lr/scheduler on rank 1 trained apart); `_state_digest` typed for NumPy scalars/arrays, bytes, sets (sorted: per-process hash seed), complex (red on 5c9d753: different values, equal digest): runner_hex_v3.py |
| 108FABD5DA7A02EB | 2026-11-10 13:00 | src/toolkit | DDP v1.3 review round: construction_other_lr/scheduler_on_rank1 (2-rank gloo), NumPy/bytes/set/complex digest test, hash-seed independence via 3 subprocesses, no false positive over 6 optimizers x 6 schedulers: test_ddp_hex_v3.py |
| 066EB8E767BEF43B | 2026-11-10 13:00 | scripts | DDP v1.3 review round: 7 new mutants (agreement at construction/after resume off, array dtype/shape, NumPy scalar, complex imaginary part, set sorting, object arrays); stop-mutant site follows the shared message: mutation_probe.py |
| 3178B24233E5D640 | 2026-11-10 13:00 | spec | v1.3 review round: section 2 same state at construction, section 6 typed digest + measured false-positive matrix + LambdaLR limit, section 7 collectives: DDP_RUNNER_v1.md |
| A853A04EED01A15F | 2026-11-10 13:40 | src/toolkit | DDP v1.3 review round 2: structured NumPy scalar with an object field (its bytes are addresses) digests by value: test_ddp_hex_v3.py |
| 0F1C947F27CD5EB8 | 2026-11-10 13:40 | scripts | DDP v1.3 review round 2: mutant for the object branch of NumPy scalars (203 mutants): mutation_probe.py |
| 03C17F13555E730A | 2026-11-10 13:40 | spec | v1.3 review round 2: section 7 measured hashing cost of the shared-state agreement (50.4M params + Adam: 0.17 s + 0.34 s): DDP_RUNNER_v1.md |
| 9750B0C7C94A1C34 | 2026-11-10 15:00 | src/toolkit | DDP v1.3 third round: digest computation agreed via run_agreed (red on f173c56: rank 0 hung 30.1 s until the gloo timeout); shared `_update_tensor_digest`, sparse layouts by coalesced COO value (red: .contiguous() crashed), also for the weights digest: runner_hex_v3.py |
| DE3C302572EA73B4 | 2026-11-10 15:00 | src/toolkit | DDP v1.3 third round: state_dict_error_rank1 (2 and 3 ranks), construction_other_lr_on_rank1 on 3 ranks, sparse digest unit test: test_ddp_hex_v3.py |
| 1B8AB7664BE4CBC3 | 2026-11-10 15:00 | scripts | DDP v1.3 third round: 4 new mutants (digest unagreed, sparse not coalesced, sparse header, sparse values); tensor-header site follows the shared encoder (207 mutants): mutation_probe.py |
| 04F478FEA39430E7 | 2026-11-10 15:00 | spec | v1.3 third round: agreed digest computation, sparse tensors, corrected collective count: DDP_RUNNER_v1.md |
| CB557A38829FF33C | 2026-11-10 21:00 | src/toolkit | NR SF-R46-01 sweep: predict_gino refuses a model without config binding unless allow_unbound=True; binding found on submodules (wrappers, DDP), two bindings refused (red on 0b3f21d: a foreign model ran under the default config): gino_adapter_hex_v3.py |
| 64AD9FE27CBE5924 | 2026-11-10 21:00 | src/toolkit | NR SF-R46-01 sweep: unbound/forged/wrapped/two-binding test; five dtype tests on test doubles opt in with allow_unbound=True: test_gino_adapter_hex_v3.py |
| 548B0DB4A70BC64F | 2026-11-10 21:00 | src/toolkit | NR SF-R46-01 sweep: validate_bundle needs an explicit expected_source_sha; source_sha_verified in the report: test_distributed_checkpoint_bundle_v1.py |
| 2AF70FEC3218AF94 | 2026-11-10 21:00 | src/toolkit | NR transfer: state_dict_error_rank1 moved to the end of the 2-rank suite (its unfixed desync failed 6 later tests: killed_by showed it): test_ddp_hex_v3.py |
| 081496395E099CD4 | 2026-11-10 21:00 | src/toolkit | NR transfer: TestMutationProbeKilledBy (failed-test parsing incl. subTests, verdicts incl. KILLED_ELSEWHERE, every expect names a real test method): test_hex_timestep_contract.py |
| 11ABBA24089A8D26 | 2026-11-10 21:00 | scripts | NR transfer (Digi #21 aggregate-kill NR): killed_by per run, Mutant.expect, verdict KILLED_ELSEWHERE; expect on 26 mutants; 5 new mutants (probe verdict, 3 GINO binding guards, bundle source binding) -> 212: mutation_probe.py |
| 4B5A6F30CFFA8E14 | 2026-11-10 21:00 | scripts/oracles | NR SF-R46-01 sweep: expected_source_sha keyword without default; report field source_sha_verified: distributed_checkpoint_bundle_v1.py |
| F7B3E8E09DA598C0 | 2026-11-10 21:00 | scripts/oracles | NR SF-R46-01 sweep: negative cases state the expected source too (local run exit 0): dcp_bundle_2rank_oracle.py |
| AD11C41A99FDB423 | 2026-11-10 21:00 | spec | Amendment 2026-11-10: config binding of predict_gino is fail-closed: GINO_ADAPTER_PHASE1_v2.md |
| 8768C1186FF5AF19 | 2026-11-11 01:10 | src/toolkit | R8 (cross-family GPT-6 R8-01, A7-R2): _comparable_state admits optimizer/scheduler/GradScaler only as built-in classes held by identity (no subclass, look-alike, method-shadowing instance, state_dict hook; composites recursive; LambdaLR/MultiplicativeLR/CyclicLR refused); digest values by exact type identity, type-name fallback removed; module extra_state digested: runner_hex_v3.py |
| 3A32C3FCCD4A3CDB | 2026-11-11 01:10 | src/toolkit | R8: TestComparableState (forgers incl. metaclass __eq__ and __class__ property, allowlist positive control, LR and update oracles), opaque/extra_state digest tests, world-1 call-site test, 2-rank lambda_lr_other_function_on_rank1 and forged_step_lr_on_rank1; step-failure harness on a genuine SGD with a step pre-hook: test_ddp_hex_v3.py |
| D1F4087221A3E78D | 2026-11-11 01:10 | spec | R8: sections 2 and 6, which states are comparable between ranks (class identity, state-determines-behaviour oracle, refusals, limits): DDP_RUNNER_v1.md |
| C48DBA6B68593E97 | 2026-11-11 01:10 | scripts | R8: 3 sites follow the code, type-name-fallback mutant replaced by the identity gate, 22 new mutants (removed/isinstance/name/set/narrowed per comparison and call site) -> 234: mutation_probe.py |
| A99940BD5E2E6C63 | 2026-11-11 03:10 | src/toolkit | R8.1 (Quella F2-A): behaviour-carrying methods held at import and compared by identity (process-wide class patch refused; torch's own profile_hook_step wrapper admitted only by code object + closure); optimizer load_state_dict pre/post hooks refused: runner_hex_v3.py |
| 8059FF96136167A9 | 2026-11-11 03:15 | src/toolkit | R8.1: TestComparableState class-method patch (SGD.step, torch's own step wrapper around a foreign function, Optimizer.state_dict, StepLR.get_lr) refused, base-class patch StepLR overrides admitted (negative control), load_state_dict hooks refused: test_ddp_hex_v3.py |
| C9BC7D6276B0CF87 | 2026-11-11 03:10 | spec | R8.1: section 6 refusal list extended (methods held at import, load_state_dict hooks), limit narrowed to patches before import: DDP_RUNNER_v1.md |
| EE34BF1BB96500DA | 2026-11-11 03:30 | scripts | Linux re-check of 51c03c0: M226 STALE since R8.1 (tuple split over lines; full probe exit 2) retargeted; new mutant for the load_state_dict hooks (235): mutation_probe.py |
| CF91829346E2FFC8 | 2026-11-11 03:30 | src/toolkit | Linux re-check of 51c03c0: fast test that every mutation site occurs exactly once (red at 51c03c0: M226): test_hex_timestep_contract.py |
| 412B74ABC51675C4 | 2026-11-12 14:30 | src/toolkit | R12 (007acc2 R10.1/R11, #106 A1-A4/B): behaviour graph held at import (whole MRO, code/globals/defaults/closure/loaded globals, no depth limit, dynamo cache); torch wrappers admitted by code+globals+cell rule (profile_hook_step, DisableContext, LR-scheduler instance step); step hooks refused; check also immediately before every distributed optimizer step: runner_hex_v3.py |
| 0712442C2F8E8532 | 2026-11-12 14:30 | src/toolkit | R12: TestBehaviourGuardR12 (positive/negative controls, A1-A4, foreign wrapper globals, in-place __code__, global/instance step hooks, instance step override, dynamo cache, B refused/admitted), world-1 patch-after-construction refused before the step; failing-step harness injects after the pre-step check instead of a step hook; base-method patch now refused: test_ddp_hex_v3.py |
| DE1BE3D274265F36 | 2026-11-12 14:30 | spec | R12: section 6 behaviour graph, wrapper rules, step hooks refused, pre-step check, limits: DDP_RUNNER_v1.md |
| D7F88B9D26A105DF | 2026-11-12 14:45 | src/toolkit | R12 self-check (the guard's own class turned on itself): DisableContext's class entries are checked with every admission (a class-level callback property would override the None the B rule trusts): runner_hex_v3.py |
| 981D3EA254638232 | 2026-11-12 14:45 | src/toolkit | R12: DisableContext class-level callback refused; B also admits LBFGS/SparseAdam after torch.compile (#106 B): test_ddp_hex_v3.py |
| 60310F89514238E1 | 2026-11-12 15:07 | src/toolkit | R12 phase 2 (DDP_RUNNER v1.4, 007acc2 R11 HX-R11-DISTRIBUTED/-NUMPY): NumPy dtypes digested by full schema (_dtype_token: structured names/order/offsets/titles/subarrays), dtype metadata refused, schema id hexantk/shared-state-digest/v2; behaviour check agreed before the step (_agree_before_step, one 1-element all-reduce; unscale_/clipping errors agreed there, no rank steps); scheduler checked and agreed before scheduler.step(); step via _step_optimizer: runner_hex_v3.py |
| 0AEB46BCCCBCED44 | 2026-11-12 15:07 | src/toolkit | R12 phase 2: structured-dtype schema, metadata, schema-id tests; 2-rank optimizer_patch_rank1 / scheduler_patch_rank1 (no rank steps / no forged schedule); unscale_ error agreed before the step (was: held); split-skip injection through the real update path; failing-step harness injects at _step_optimizer (all new/changed tests red at 4e6bcf0): test_ddp_hex_v3.py |
| 634BDF255FC2B944 | 2026-11-12 15:07 | spec | R12 phase 2: version 1.4, section 3 item 6 pre-step agreement, section 6 typed dtype schema and agreed pre-step/scheduler checks, section 7 cost, section 8 evidence and the agreement-window limit: DDP_RUNNER_v1.md |
| 5549490AE0953CD7 | 2026-11-12 15:07 | scripts | R12 phase 2: 10 new mutants (schema branch, field name, offset, metadata, schema id, pre-step all-reduce, agreement call, no-hold of agreed error, optimizer check, scheduler check); 5 mutants retargeted to the changed lines (take/if not take, three dtype-token digest lines) instead of left STALE (245): mutation_probe.py |
| CC20675DB9FCF06C | 2026-11-12 15:27 | src/toolkit | R12 phase 2 self-review (of 3b11876): the pre-step all-reduce also carries the skip decision (2 elements, one collective), a norm-skip split is refused before any rank steps; whatever leaves _agree_before_step (also a failure of its own collective) is raised at once, never held into the next collective on a broken group: runner_hex_v3.py |
| 89D643177F897826 | 2026-11-12 15:27 | src/toolkit | R12 phase 2 self-review: pre-step collective failure raised not held, norm split refused with unchanged weights (red at 3b11876); GradScaler checked on a skipped step, 3-rank middle-rank refusal (red at 4e6bcf0); scaler_skip_split_* (2/3 ranks) keep the post-step split check of section 3.7 pinned: test_ddp_hex_v3.py |
| B1964CC482F1848C | 2026-11-12 15:27 | spec | R12 phase 2 self-review: 2-element pre-step agreement (skip split), no hold of a failed agreement, CI under TORCH_DISTRIBUTED_DEBUG=DETAIL with positive control, evidence: DDP_RUNNER_v1.md |
| 5269C161372CC1A9 | 2026-11-12 15:27 | scripts | R12 phase 2 self-review: pre-step mutant retargeted to the 2-element all-reduce; 3 new mutants (split refused before the step, no hold of a failed agreement, GradScaler checked on a skip) (248): mutation_probe.py |
| 87407E328F7A8074 | 2026-11-13 09:37 | src/toolkit | DDP_RUNNER v1.5 WP1: the shared-state agreement also runs at the end of every epoch (before its checkpoints) and before every mid-epoch save (buffers left out there, n_averaged kept); _module_digest takes a skip set: runner_hex_v3.py |
| EC3806776652E6A9 | 2026-11-13 09:37 | src/toolkit | DDP_RUNNER v1.5 WP1: rank 1 halves its gradients after the all-reduce (clip_grad_norm_ patch, DDP comm hook on one rank, before a mid-epoch save; middle rank of 3) -> DistributedContractError naming model weights on every rank, no checkpoint; unpatched positive controls: test_ddp_hex_v3.py |
| B04AA72201B52CDC | 2026-11-13 09:37 | scripts | DDP_RUNNER v1.5 WP1: 4 new mutants (end-of-epoch agreement removed, mid-save agreement removed, mid-save buffers included, mid-save skip of every state entry) (252): mutation_probe.py |
| E41E4D133BD744D9 | 2026-11-13 11:29 | src/toolkit | DDP_RUNNER v1.5 WP2: a wrapper rule holds the builtins of the function its code is nested in; _wrapper_cells refuses a wrapper made with other __builtins__ (same code, same globals, same cells): runner_hex_v3.py |
| 0FB88BE1E8CE868D | 2026-11-13 11:29 | src/toolkit | DDP_RUNNER v1.5 WP2: torch's profile_hook_step wrapper around the held SGD.step, made while __builtins__ pointed at a forged mapping, is refused; the genuine wrapper of torch passes (negative control): test_ddp_hex_v3.py |
| CEE7BDCFCBCD456B | 2026-11-13 11:29 | scripts | DDP_RUNNER v1.5 WP2: 1 new mutant (builtins identity check removed from _wrapper_cells) (253): mutation_probe.py |
| D6197D28146BF433 | 2026-11-13 11:29 | spec | DDP_RUNNER v1.5: version note (WP1 shared-state agreement at every epoch end and before every mid-epoch save, buffers left out mid-epoch), section 6 and section 7 collectives: DDP_RUNNER_v1.md |
| 9D9E4253C7AFAFA3 | 2026-11-13 11:44 | spec | DDP_RUNNER v1.5 evidence (section 8): WP1 red on 47cda7f, WP2 forged-builtins wrapper, DK-20261113T103102-a4e0c31550f0 6/6 at c06834b, 233 passed + 298 subtests; full probe (253) not run: DDP_RUNNER_v1.md |
| B934B503F5681012 | 2026-11-13 10:57 | src/toolkit | Codex P2 on aac364f: non-str NumPy field titles refused (repr of e.g. a frozenset follows PYTHONHASHSEED); buffer-free digest leaves out every alias of a buffer (named_buffers(remove_duplicate=False), model and EMA): runner_hex_v3.py |
| 2820EB46BEC59A81 | 2026-11-13 10:57 | src/toolkit | Codex P2 on aac364f: non-str field title refused under two hash seeds (str title still in the schema); aliased BatchNorm left out of the buffer-free digest of model and EMA (both red at aac364f): test_ddp_hex_v3.py |
| 4C1A2C5A45509E82 | 2026-11-13 10:57 | spec | Codex P2 on aac364f: buffer aliases left out, non-str field titles refused: DDP_RUNNER_v1.md |
| EE223591B6FD395B | 2026-11-13 10:57 | scripts | M107/M190/M198 retargeted (stale since WP1 7d8875e), M252 retargeted to remove_duplicate=False; 3 new mutants for the Codex P2 fixes (256): mutation_probe.py |
| D2DB1500AF2A25DA | 2026-11-16 18:35 | src/toolkit | 007acc2 R14 P1 collective order: TestCollectiveOrderCheck (2 ranks) and ...ThreeRanks (middle rank deviates) prove the DETAIL step really checks collective order (wrapped backend, mismatch refused on every rank at once, group still usable); skipped without DETAIL: test_ddp_hex_v3.py |
| 9B6CCE9E73D60900 | 2026-11-16 18:35 | scripts/oracles | in-repo, 007acc2 R14 section 6: isolates the DETAIL SIGSEGV (minimal gloo vs minimal DDP vs runner; GLOO backend class and DDP-logged gloo_num_threads); diagnosis tool, not in CI: ddp_detail_isolation_probe.py |
| 82F02C10AFB51B70 | 2026-11-16 18:35 | spec | DETAIL boundary (R14): SIGSEGV is torch's Logger static_cast of the DETAIL wrapper, latent on 2.6.0; collective-order tests; NCCL not run: DDP_RUNNER_v1.md |
| BEAE48FBF403720D | 2026-11-16 19:01 | src/toolkit | DDP_RUNNER v1.6 WP3: carriers (functools.partial, partialmethod, lru_cache wrapper) held with their parts (_carried, _carrier_problem); behaviour-carrying leaves of an unknown kind listed (_GRAPH.unheld) and refused via _PINS_MISSING: runner_hex_v3.py |
| 708D45C33DB5D2D1 | 2026-11-16 19:01 | src/toolkit | DDP_RUNNER v1.6: TestCarriersWP3 (11 tests, red at 347abaf); both resume tests require the message of the resume (full probe at 347abaf: M193 KILLED_ELSEWHERE): test_ddp_hex_v3.py |
| CCA3203BC4783B92 | 2026-11-16 19:01 | spec | DDP_RUNNER v1.6: WP3 carriers (section 6), crash matrix 39/39 plain and DETAIL, limit named: resume with 3 or more ranks not bitwise (gloo all-reduce order, DDP bucket rebuild), full probe 255/256 at 347abaf and the M193 test fix (section 8): DDP_RUNNER_v1.md |
| 64963EEC7FDD914E | 2026-11-16 19:01 | scripts | DDP_RUNNER v1.6 WP3: 11 new mutants (carrier func/args/keywords checks, reach through carriers, unknown-kind listing, exact carrier/descriptor types, unheld refusal, lru __wrapped__) (267): mutation_probe.py |
| 61AC06F1D6F8C7E2 | 2026-11-16 19:01 | scripts/oracles | new 2026-11-16 (in-repo, no external source): crash/stall fault matrix of the real runner as a 2- and 3-rank gloo job, invariants I1-I4, all-reduce order premise probe (007acc2 A7 R2-HX107-01): ddp_crash_matrix_oracle.py |
| EF1BD53ADE38208D | 2026-11-16 19:32 | spec | DDP_RUNNER v1.6 evidence: full probe 267/267 at 748326d: DDP_RUNNER_v1.md |
| FCD78D0AEB502638 | 2026-11-16 19:45 | src/toolkit | merge of the base branch (R14 collective-order tests, 9372baa) with DDP_RUNNER v1.6 (TestCarriersWP3, resume message): test_ddp_hex_v3.py |
| 547648448D1FEED9 | 2026-11-16 19:45 | spec | merge of the base branch (R14 DETAIL boundary, 9372baa) with DDP_RUNNER v1.6: DDP_RUNNER_v1.md |
| 5FC1592849449C99 | 2026-11-09 19:18 | scripts | static validity: static_invalid() (mutated module parses, every self.<name> of a replacement exists in its module), run_mutant reports such a mutant INVALID instead of KILLED (40ff255 left a mutant calling the removed _scaler_active(), killed by AttributeError): mutation_probe.py |
| 2C843A4498996E03 | 2026-11-09 19:18 | src/toolkit | test_every_mutant_is_statically_valid (whole catalogue in the unit gate: site once, parses, self.<name> defined) + test_static_invalid_catches_the_40ff255_case: test_hex_timestep_contract.py |
| 47B8F0B2BF99A65B | 2026-11-16 21:00 | scripts | #103 onto main (18ab389): static_invalid() kept next to judge()/killed_by; the static early exit of run_mutant_detail returns ("INVALID", []) like judge(), not the bare string: mutation_probe.py |
| 37E4206122F230AE | 2026-11-16 21:00 | src/toolkit | #103 onto main: test_run_mutant_reports_a_stale_mutant_invalid_without_running (verdict shape of the static early exit, no test run, no byte change): test_hex_timestep_contract.py |
| 5FC86949E5C4524D | 2026-11-24 09:00 | scripts | #103 onto main 75fdc57 (DDP_RUNNER v1.6, 267 mutants): static_invalid() and its INVALID early exit kept beside judge()/killed_by and the W3 carrier mutants; no catalogue change: mutation_probe.py |
| 7BD737D4581E12EF | 2026-11-24 09:30 | scripts | 2026-11-24: static_invalid also refuses a replacement that leaves a global name newly unresolved (_unresolved_globals via symtable, like pyflakes/ruff F821; removed free helper without self.); no catalogue change: mutation_probe.py |
| 8EA13FDC6E4FC757 | 2026-11-24 09:30 | src/toolkit | test_static_invalid_catches_a_removed_module_level_helper (stale free helper INVALID; later def, builtin, parameter, import, local and a pre-existing unresolved name are no reason; red without the rule): test_hex_timestep_contract.py |
| 0D1F3395EA0D17E3 | 2026-11-19 23:55 | src/toolkit | in-repo neu 2026-11-19 (GINO durch den Runner, spec/GINO_TRAINING_PHASE1_v1.md): GinoRunnerModule (tensor-only state bound to the config digest), RelativeL2Loss, RunnerPairDataset, Phase1TrainingRecipe, build_phase1_runner, mean_rel_l2: gino_training_hex_v3.py |
| 2CAB5C1DCF51489D | 2026-11-19 23:55 | src/toolkit | in-repo neu 2026-11-19: 34 tests on synthetic tensors (27 with a stand-in backend, 7 with neuraloperator 2.0.0), resume bitwise at the epoch boundary and inside an epoch: test_gino_training_hex_v3.py |
| 0D58563A091E527D | 2026-11-19 23:55 | spec | in-repo neu 2026-11-19 (PROPOSED): the pinned GINO through the training runner, findings at main 18ab389, open owner questions: GINO_TRAINING_PHASE1_v1.md |
| 614D398F8E05D83F | 2026-11-19 23:55 | scripts | GINO through the runner: 22 new mutants (one guard off each, expect = its test) -> 257: mutation_probe.py |
| 6BAE69D1B3ACCB44 | 2026-11-19 23:55 | scripts/oracles | in-repo neu 2026-11-19: evidence writer, real GINO through the runner without the module (failures as recorded) and with it: gino_runner_integration_oracle.py |
| 3BEEC5BCAEB5839C | 2026-11-23 13:00 | scripts | merge of #111 (22 GINO-runner mutants) with main 75fdc57 (DDP_RUNNER v1.6, 267 mutants): both catalogue blocks kept, constants W3 and GT..GR side by side -> 289: mutation_probe.py |
| 4600169DF8549DF3 | 2026-11-23 14:30 | src/toolkit | GINO under DDP on gloo (spec/GINO_TRAINING_PHASE1_v1.md 8a): premise test test_ddp_on_gloo_refuses_the_complex_spectral_weights (1 gloo rank: complex broadcast and DDP(GinoRunnerModule) refused with "Invalid scalar type", all-reduce accepted; negative control with the complex parameters excluded): test_gino_training_hex_v3.py |
| C9FA38016AFD2A09 | 2026-11-23 14:30 | spec | version 1.1: section 8a DDP on gloo measured (complex64 spectral weights, gloo broadcast refuses complex; parametrize refused by tltorch; exclude-and-average option measured, not adopted), owner question 7: GINO_TRAINING_PHASE1_v1.md |
| 9DEC1EBA2BF7A8A2 | 2026-11-23 14:30 | scripts/oracles | in-repo neu 2026-11-23: evidence writer, GinoRunnerModule under 2-rank gloo DDP (premise, parametrize, exclude-and-average vs single process with SGD and Adam), source bound: gino_ddp_gloo_oracle.py |
| CD5BE507CB64261E | 2026-11-23 16:00 | src/toolkit | self-review 2026-11-23: test_spectral_budget_formula_bounds_the_real_spectral_weights (spec G4 formula vs the bytes of the real complex spectral parameters, n_modes 3-6; external review read m/2 + 1 as 5.5): test_gino_adapter_hex_v3.py |
| 3E4EA58FC0CB43BA | 2026-11-23 16:00 | spec | Amendment 2026-11-23: spectral budget m is even so m/2 is an integer, checked against the backend; DDP on gloo cannot wrap the real GINO (GINO_TRAINING_PHASE1 8a): GINO_ADAPTER_PHASE1_v2.md |
| 178CF3665AA05A12 | 2026-11-23 16:00 | spec | version 1.2: 8a mechanism at source level (broadcast without view_as_real), CI premise on 2.6.0+cpu, rounding control (part D), emulated init_sync=False fails in backward (part E, option 3): GINO_TRAINING_PHASE1_v1.md |
| 4EF6D11C94377B38 | 2026-11-23 16:00 | scripts/oracles | parts D (rounding control without distribution: full batch vs accumulated halves, SGD vs Adam) and E (emulated init_sync=False: construction ok, backward refused): gino_ddp_gloo_oracle.py |
| 8A5240EF5E60DB74 | 2026-11-27 18:00 | scripts/oracles | in-repo neu 2026-11-27: evidence writer, option 4 of GINO_TRAINING_PHASE1 8a (complex weights as real views of the same storage inside DDP's reducer, functional_call): premise, gradients 2 gloo ranks vs single-process halves (bitwise) and full batch (64 eps32 operand scale), optimizer SGD/Adam complex vs view, alias, runner under DETAIL with and without the views in the state dict, source bound: gino_ddp_realview_oracle.py |
| B07FADDA5372BDE0 | 2026-11-27 18:00 | spec | version 1.3: section 8a option 4 (real views inside DDP's reducer) measured, not adopted; torch main broadcast source read: GINO_TRAINING_PHASE1_v1.md |
| 850BFF660AF9B23D | 2026-11-27 18:00 | scripts | merge of main 2ebe471 (#113: static_invalid with free-name rule) into #112 (289 mutants incl. 22 GINO-runner): catalogue and static check combined, no catalogue change: mutation_probe.py |
| 3EF950B5B6B3EB6A | 2026-11-27 19:00 | src/toolkit | owner decision 2026-11-27 (GINO never data-parallel): DataParallelRefusedError (code HEXANTK-DDP-REFUSED), DATA_PARALLEL_REFUSAL_ATTR, refuse_data_parallel: ddp_hex_v3.py |
| 6B181B7B835B739A | 2026-11-27 19:00 | src/toolkit | DDP_RUNNER v1.7: a model marked DATA_PARALLEL_REFUSAL_ATTR is refused (distributed=True without group before the missing-group error, with group inside the agreed construction; DDP model with distributed=False): runner_hex_v3.py |
| BCE6BD2B63FAB8F1 | 2026-11-27 19:00 | src/toolkit | build_gino marks every model with GINO_DATA_PARALLEL_REFUSAL (GINO_TRAINING_PHASE1 8a, owner 2026-11-27): gino_adapter_hex_v3.py |
| 2153EF4EBEEAE8F5 | 2026-11-27 19:00 | src/toolkit | GinoRunnerModule carries the data-parallel refusal on its class (owner 2026-11-27, 8a): gino_training_hex_v3.py |
| 19F197F0331DF881 | 2026-11-27 19:00 | src/toolkit | TestNeverDataParallel (no group, gloo world 1, DDP model with distributed=False; negative controls non-GINO and single process) + TestRealBackend.test_every_built_gino_refuses_data_parallel: test_gino_training_hex_v3.py |
| 241CB1B7253D8660 | 2026-11-27 19:00 | src/toolkit | refuse_data_parallel reads the mark on any submodule, any value; error type and code: test_ddp_hex_v3.py |
| CD464CF869189842 | 2026-11-27 19:00 | spec | version 1.4: owner decision on question 7 = (a) never data-parallel; typed refusal; option 4 documented, not implemented: GINO_TRAINING_PHASE1_v1.md |
| 241E842C3DA04A73 | 2026-11-27 19:00 | spec | version 1.7: precondition row DataParallelRefusedError for a model marked DATA_PARALLEL_REFUSAL_ATTR: DDP_RUNNER_v1.md |
| CA6243595270A5D2 | 2026-11-27 19:00 | spec | Amendment 2026-11-27: build_gino marks its model as never data-parallel (owner decision): GINO_ADAPTER_PHASE1_v2.md |
| E2645758D00CCA56 | 2026-11-27 19:30 | src/toolkit | discrimination run DK-20261127T181922: a missing build_gino mark now fails the assertion (getattr default) instead of an AttributeError: test_gino_training_hex_v3.py |
| B144D3DD9C930F5A | 2026-11-27 19:30 | src/toolkit | discrimination run DK-20261127T181922: the negative control (unmarked model, non-module) fails as an assertion when refused, not as an error: test_ddp_hex_v3.py |
| 697C3843CAE10C26 | 2026-11-29 00:30 | scripts | owner Q7 = (a): 6 mutants for the never-data-parallel refusal (mark search, three runner sites, build_gino mark, GinoRunnerModule class attribute), each KILLED by its named test (measured) -> 295: mutation_probe.py |
| 1DBDE3362A64742A | 2026-11-29 01:30 | src/toolkit | Codex P2 on #112: Phase1TrainingRecipe stores its checked integer settings as Python int (a NumPy integer gave the Python int's digest, the build refused it), spec 1.5 section 5: gino_training_hex_v3.py |
| 57B3F2D64EC6106D | 2026-11-29 01:30 | src/toolkit | Codex P2 on #112: test_numpy_integer_settings_build_the_run_of_their_python_ints (red without the fix: TypeError in the build, field types np.int64/np.int32): test_gino_training_hex_v3.py |
| 6C559540FD1DE432 | 2026-11-29 01:30 | spec | version 1.5: recipe integers stored as Python int (section 5); both DDP oracles measure under the owner decision, part F checks the refusal (section 8a); evidence r3/realview r2: GINO_TRAINING_PHASE1_v1.md |
| D669065BBDD80D82 | 2026-11-29 01:30 | scripts/oracles | Codex P2 on #112: part C lifts the never-data-parallel mark for its own run (measurement only, rank process only), new part F checks the refusal on 2 gloo ranks: gino_ddp_gloo_oracle.py |
| E0FF1033ABAC1160 | 2026-11-29 01:30 | scripts/oracles | Codex P2 on #112: part E lifts the never-data-parallel mark for its own run via gino_ddp_gloo_oracle._refusal_lifted (measurement only): gino_ddp_realview_oracle.py |
| 5C78E258DA65ECB9 | 2026-11-29 01:30 | scripts | Codex P2 on #112: 1 mutant, recipe integers checked but not stored, bound to test_numpy_integer_settings_build_the_run_of_their_python_ints -> 296: mutation_probe.py |
| 384DB33E654B24DD | 2026-11-16 21:30 | scripts | merge of main 18ab389 into the #98/#105 line: main's catalogue (DDP v1.3, NR transfer, R8/R8.1/R12, 235) plus the 23 D-T1/HNTK-98-01 mutants of the line -> 258; subset probe of the 23 on the merge: 23/23 KILLED: mutation_probe.py |
| 9AB8B1CB66BEB2F5 | 2026-11-24 10:00 | scripts | merge of #105 (HNTK-98-01, 23 D-T1/split-probe mutants) onto main 75fdc57 (DDP_RUNNER v1.6, 267): both catalogue blocks kept -> 290: mutation_probe.py |
| 427D77EFFAA14119 | 2026-11-27 19:30 | scripts | merge of main 2ebe471 (#113: static_invalid with free-name rule) into the #114 line (290 mutants incl. 23 D-T1/HNTK-98-01): catalogue and static check combined by git without conflict, no catalogue change: mutation_probe.py |
| EAF60D12749CDB69 | 2026-11-29 01:30 | src/toolkit | Codex P2 x3 on #114 @0d3b432: training_order from factors via thin QR (no dense (M, M)), overwrite inputs disjoint from training rows, target relation requires the error to move only where an independent evaluation says it must: phase1_protocol_hex_v3.py |
| D48298DCF518F6EF | 2026-11-29 01:30 | src/toolkit | Codex P2 x3 on #114: Codex's own examples (triangle_hex_lattice(3) collision, (4) null space), no dense operator built, stale-target negative control; the three finding tests red on 0d3b432: test_phase1_protocol_hex_v3.py |
| 431D56FA39EB41A5 | 2026-11-29 01:30 | spec | section 2c amendment 2026-11-29 (Codex review of #114): training_order from factors, disjoint overwrite, target relation conditioned on an independent evaluation: PHASE1_PROTOCOL_v1.md |
| 330DDBFE4D4FF4CD | 2026-11-29 02:10 | src/toolkit | ruff E501 on 4563b4c (stacked gate red): one docstring line of comparator_split_probe wrapped, no code change: phase1_protocol_hex_v3.py |
| 62221D96D6677030 | 2026-11-29 02:45 | src/toolkit | Codex P2 on #114 at 7e83ba2: substituted targets -y[::-1] (exact, every metric denominator kept) instead of y[::-1] + 1.0 (a row of -1 became a zero target, ValueError); reversal only where negation gives the targets back: phase1_protocol_hex_v3.py |
| F89BFAD063274192 | 2026-11-29 02:45 | src/toolkit | Codex P2 on #114 at 7e83ba2: 2 tests (Codex's example; antisymmetric targets with a stale-target path), each red without its part of the fix: test_phase1_protocol_hex_v3.py |
| F453D9A046F719EE | 2026-11-29 02:45 | spec | amendment 2026-11-29 to section 2c, item (4): substituted targets inside the metrics' domain (Codex P2 on #114 at 7e83ba2): PHASE1_PROTOCOL_v1.md |
| 73A0435FEC0A8C1B | 2026-11-30 11:17 | src/toolkit | review 2026-11-30 on #114 at 294625d: substitute targets checked against the base predictions (-y[::-1] kept the denominators, not the finite H1 numerator), replacement inputs x / 2 + shift where 2 x overflows, unevaluable relations reported as not holding instead of raising: phase1_protocol_hex_v3.py |
| 4B2FCF7F139AC557 | 2026-11-30 11:17 | src/toolkit | review 2026-11-30 on #114 at 294625d: 5 tests (finite numerators, finite replacement inputs, replaced set outside the domain reported, targets relation reports, exact-swap control): test_phase1_protocol_hex_v3.py |
| 76B227EF545EDA97 | 2026-11-30 11:27 | src/toolkit | review 2026-11-30 on #114: the probe helper of the 5 tests reports any raise of the probe as a test failure (a crash of a mutant is an assertion, not an error): test_phase1_protocol_hex_v3.py |
| 4DC2968B8DB50AFE | 2026-11-30 11:17 | spec | amendment 2026-11-30 to section 2c, item (5): the probe stays inside the metrics' domain or reports (review on #114 at 294625d): PHASE1_PROTOCOL_v1.md |
| 5885C5D1B02F337C | 2026-11-30 14:00 | src/toolkit | Codex P2 on #114 at 7dbaa5f: _factored_relative_distance scales each QR factor by a power of two (exact) before products and norms; a nonzero operator near 1e-200 gave 0/0 = NaN, near 1e200 inf/inf: phase1_protocol_hex_v3.py |
| 65EA6871D706353A | 2026-11-30 14:00 | src/toolkit | Codex P2 on #114 at 7dbaa5f: test_training_order_does_not_depend_on_the_operators_units, red at 7dbaa5f: test_phase1_protocol_hex_v3.py |
| 0ABBBF0BB4C353B5 | 2026-11-30 14:00 | spec | amendment 2026-11-30 to section 2c, item (6): training_order independent of the operator's units (Codex P2 on #114 at 7dbaa5f): PHASE1_PROTOCOL_v1.md |
| C454723ED2CA16F9 | 2026-11-30 14:30 | src/toolkit | Codex P2 on #114 at 7dbaa5f (second): _replacement_inputs shifts row j by (0.5 + k) * max(1, 2^(e_j - 20)) and counts 2 * rows * train + 1 steps; a unit shift rounded away near 1e307 and 64 attempts raised RuntimeError: phase1_protocol_hex_v3.py |
| 2F993FB3AC8B15C4 | 2026-11-30 14:30 | src/toolkit | Codex P2 on #114 at 7dbaa5f (second): test_replacement_shifts_move_every_row_and_always_find_a_free_one, red at d902897: test_phase1_protocol_hex_v3.py |
| 08EDD996018B2F33 | 2026-11-30 14:30 | spec | amendment 2026-11-30 to section 2c, item (7): representable replacement shifts, counting bound (Codex P2 on #114 at 7dbaa5f): PHASE1_PROTOCOL_v1.md |
| 93EC8D3CE33089E9 | 2026-11-30 15:30 | scripts | merge of main 5292579 (#112: 22 GINO-runner, 6 refusal and 1 recipe mutants, 296) into the #114 line (23 D-T1/split-probe mutants): both catalogue blocks kept, auto-merged; plus 13 split-probe mutants of the Codex/review rounds on #114 (2c items 1-7), each red at its named test in a discrimination run -> 332: mutation_probe.py |
| 00A8F473D90B66B7 | 2026-11-30 17:30 | src/toolkit | independent review 2026-11-30 of d902897/675c366: _factored_relative_distance scales only the norms of the QR products (_frobenius_norm), numpy division (fail closed); _replacement_shift_unit max(1, 2^(e_j - 2 - L)) keeps every step finite: phase1_protocol_hex_v3.py |
| 6DFB600A2F962291 | 2026-11-30 17:30 | src/toolkit | independent review 2026-11-30: test_training_order_keeps_the_cross_terms_of_unbalanced_factors (red at 9d9cdb9), test_replacement_shift_unit_keeps_every_step_finite_and_distinct: test_phase1_protocol_hex_v3.py |
| DB649F34417CC0CF | 2026-11-30 17:30 | spec | amendment 2026-11-30 to section 2c, item (8): independent review of items (6)/(7), norms scaled not factors, shift unit sized to the steps: PHASE1_PROTOCOL_v1.md |
| 6F18B3DD6B70FB78 | 2026-11-30 17:30 | scripts | independent review 2026-11-30 (2c item 8): 3 split-probe mutants retargeted (norm scaling, shift unit, step count), 3 new (per-factor scaling, python division, unit 2^(e-20)), each red at its named test -> 335: mutation_probe.py |
| 7EFE77C785919EDB | 2026-11-30 18:30 | spec | section 2c item (8): limit stated (factors near the subnormal range lose precision inside the QR, review 2026-11-30) and the full probe 335/335 at a974783: PHASE1_PROTOCOL_v1.md |
| 0FC665DF0ABE76FE | 2026-11-30 22:10 | src/toolkit | ADR-003 E1 = A (owner 2026-11-08, E1108-01): _REGISTERED_REFINEMENTS = (1, 2), the decision requires 14 points (k = 1 "none", k = 2 "linear"); PROPOSED_REFINEMENTS stays the pilot set: phase1_protocol_hex_v3.py |
| 36798E32A457744A | 2026-11-30 22:10 | src/toolkit | ADR-003 E1 = A: decision tests on the registered two-block curve (_registered_curve, dominated k = 2 echo), block order / k = 4 / exact / none / Richardson refused, k = 1 decision unchanged (negative control), k = 2 front extends the decidable range (positive control): test_phase1_protocol_hex_v3.py |
| DBD46689416FBBE5 | 2026-11-30 22:10 | spec | section 2a / 5a: owner decision ADR-003 E1 = A, refinements k in (1, 2), 14 registered points: PHASE1_PROTOCOL_v1.md |
| 1C20A8BAA73F9059 | 2026-11-30 22:10 | spec | section 4 cost-accuracy curve k in (1, 2) with timed linear prolongation (ADR-003 E1 text block), section 8 amendment note E1108-01; status stays DRAFT: PREREGISTRATION_PHASE1_v1.md |
| F8304A4AD3FCD0A4 | 2026-12-01 00:30 | spec | merge main f221d26 (#91) into the E1 line: section 8 keeps #91's 2026-10-29 approval-candidate paragraph, then the E1108-01 note (date order); section 4 E1 text unchanged at lines 134-137; status stays DRAFT: PREREGISTRATION_PHASE1_v1.md |
| 31C924DD72CA88BF | 2026-12-02 19:22 | spec | text follow-up to the E1108-01 amendment (review finding P3, #116): section 4 Method names the solve lattice N_solve = k N_eval, section 8 dated note; no rule, threshold or number changed, line numbers of sections 1-7 unchanged; status stays DRAFT: PREREGISTRATION_PHASE1_v1.md |
| 97F3B3E9593E718D | 2026-12-02 19:37 | src/toolkit | test_the_clock_reads_only_the_timed_calls also counts the prolongations between start and stop reading (a prolongation moved in front of the clock was not noticed, mutant M11); test count unchanged: test_phase1_protocol_hex_v3.py |
| 1AD7E745C008FD9C | 2026-12-03 15:42 | src/toolkit | ADR-003 E1d diagnostic (2026-12-03): refinement_sensitivity / chord_lift (per-block readings, guarded readings reference_or_all and every_front, exact chord lift; grade diagnostic, no rule, threshold or registered number changed) and registered_baseline_curve (one call with every registered curve setting); module docstring names the registered refinements k in (1, 2): phase1_protocol_hex_v3.py |
| 115D516068AAC4C9 | 2026-12-03 15:42 | src/toolkit | TestRegisteredBaselineCurve (2) and TestRefinementSensitivity (14): F3 flip, mirror case, controls, guard property over 400 curves, exact chord-lift maximum, rounding floor; 1513 tests: test_phase1_protocol_hex_v3.py |
| 79688D4DA7394755 | 2026-12-03 15:42 | spec | section 5a registered producer paragraph, new section 5b refinement sensitivity of a decision (amendment 2026-12-03, ADR-003 E1d, DIAGNOSTIC); no rule changed: PHASE1_PROTOCOL_v1.md |
| A047206ED3D8A72A | 2026-12-03 15:42 | scripts | 10 mutants for refinement_sensitivity / chord_lift / registered_baseline_curve, each with its named test; catalogue 345: mutation_probe.py |
| FB91886809658389 | 2026-12-03 17:18 | src/toolkit | E1d correction after independent review (2026-12-03): guarded readings tied to the registered rule (evaluable only where it is, never add a claim; the first version claimed from a dominated block where the front of all blocks is not evaluable), context readings block_envelope / attained_points, one chord lift per block, interpolation_robust, ratios capped at the largest float: phase1_protocol_hex_v3.py |
| 51E4E0A15442AAA4 | 2026-12-03 17:18 | src/toolkit | TestRefinementSensitivity 19: the two review counterexamples, guard never weaker than the registered decision (directions counted separately), ordering of the readings, block envelope, chord between two blocks, strict JSON; 1518 tests: test_phase1_protocol_hex_v3.py |
| 372257CA143DBB4A | 2026-12-03 17:18 | spec | section 5b rewritten after independent review: guards tied to the registered rule (correction note), context readings, chord lift per block, pilot r2 cross-block chord; DIAGNOSTIC, no rule changed: PHASE1_PROTOCOL_v1.md |
| 135880AF6050E724 | 2026-12-03 17:18 | scripts | E1d mutants retargeted to the corrected guard and 8 new (guard refusal, block envelope, attained points, robustness flag, lift per block, ratio cap); catalogue 353: mutation_probe.py |
| FF7245FC257D602B | 2026-12-03 22:55 | src/toolkit | review round 2 (2026-12-03, no P1): docstrings only -- ordering of the readings holds up to the rounding of exp(interp(log)), in-block interpolation stated as an assumption; no code changed: phase1_protocol_hex_v3.py |
| B283A2D234CE9960 | 2026-12-03 22:55 | src/toolkit | review round 2: test_exact_ties_keep_the_strict_inequality_of_the_rule (GINO equal to a measured time or error; five mutants survived the class before); 1519 tests: test_phase1_protocol_hex_v3.py |
| 522A242A0F06970E | 2026-12-03 22:55 | spec | section 5b after review round 2: ordering up to rounding, in-block chord is an assumption and not a measurement, pilot ratios are sampled maxima, exact ties pinned; no rule changed: PHASE1_PROTOCOL_v1.md |
| D51BB762860A48CE | 2026-12-03 22:55 | scripts | 5 tie mutants of review round 2 (attained points, context claim, block envelope ends); catalogue 358: mutation_probe.py |
| 0E444FCD17268D59 | 2026-12-04 17:31 | src/toolkit | E1d pilot on every lattice (2026-12-04): _sensitivity_readings split out of refinement_sensitivity (pure refactor, report unchanged, mutant-targeted lines verbatim) so the pilot oracle reads with this code, not a copy; no rule changed: phase1_protocol_hex_v3.py |
| AF47EB1D08CE5F81 | 2026-12-04 17:31 | src/toolkit | test_the_reading_core_is_the_report_without_the_decision (dominated, F3, below the chord, mirror); 1520 tests: test_phase1_protocol_hex_v3.py |
| 216B79200957F079 | 2026-12-04 17:31 | scripts | 1 mutant for the split reading core (report context reversed); catalogue 359: mutation_probe.py |
| CA20468B9AB01AB5 | 2026-12-04 17:31 | scripts/oracles | new: ADR-003 E1d on pilot ids for every registered lattice N = 16, 32, 64, 128 (registered_baseline_curve, front blocks, chords between blocks, exact chord lifts, map of hypothetical outcomes read with _sensitivity_readings); DIAGNOSTIC, decides nothing: e1d_refinement_sensitivity_pilot.py |
| 309C7BD361B12811 | 2026-12-04 19:30 | spec | section 5b: pilot on every registered lattice N = 16, 32, 64, 128 (no lift, guards change no cell, context readings 0.6-1.6 % of cells); DIAGNOSTIC, no rule changed: PHASE1_PROTOCOL_v1.md |
| 367B49F7B1994BF7 | 2026-12-04 20:00 | scripts/oracles | v2 after self-review: timing-noise study of the chord lift (seeded factors on the wall times), --dataset-seed, --reread of a stored report (readings must come back), pilot r2 cross-check compares the dataset digest and fails on a missing reference instead of skipping; DIAGNOSTIC, decides nothing: e1d_refinement_sensitivity_pilot.py |
| 69B32E173CAA3579 | 2026-12-04 20:00 | src/toolkit | new: the pilot oracle's arithmetic against closed forms and against the committed measurement (23 tests); 1543 tests: test_e1d_pilot_oracle.py |
| 87BB243CB1A6BC6E | 2026-12-04 20:00 | scripts | 11 mutants for the pilot oracle (one guard or formula each); catalogue 370: mutation_probe.py |
| 26C24156CF6E2616 | 2026-12-04 20:12 | src/toolkit | independent review of #118 (finding 9): _sensitivity_readings takes a check called with the front of all blocks before any further reading; refinement_sensitivity passes its tripwire, which fires where it fired before the split; report unchanged, no rule changed: phase1_protocol_hex_v3.py |
| 4E84938171241C84 | 2026-12-04 20:12 | src/toolkit | the tripwire test also refuses any guarded reading after an inconsistent front of all blocks: test_phase1_protocol_hex_v3.py |
| 5E93A03C07CFDE58 | 2026-12-04 20:12 | scripts/oracles | independent review of #118: map counts split by chord type (between blocks / inside one block), grid-free band areas in square decades, exact supremum e0/e1, wall_time_ci_s kept, registered (domain, N) pair named per case, front pattern under timing noise; counts are grid dependent and say so; DIAGNOSTIC, decides nothing: e1d_refinement_sensitivity_pilot.py |
| 31AAB05CA91D0ECE | 2026-12-04 20:12 | src/toolkit | band areas and chord type against closed forms, registered pairs, stored fields come back (26 tests); 1546 tests: test_e1d_pilot_oracle.py |
| F54AB2B416DAF4DB | 2026-12-04 20:12 | scripts | tripwire mutant retargeted to the closure, 1 mutant for its order, 5 more for the pilot oracle; catalogue 376: mutation_probe.py |
| 3746CE02F84EE84E | 2026-12-04 20:20 | src/toolkit | CI (numpy 2.5.5 beside 2.5.3): the re-reading test compared floats and the place of an exact tie bit for bit; floats now to 1e-9 relative, tie places skipped, discrete fields exact, first difference named (27 tests); 1547 tests: test_e1d_pilot_oracle.py |
| 28AC14A1F5E27F5E | 2026-12-04 21:00 | spec | section 5b: pilot corrected after review (five registered pairs, guards follow from no lift, cells by chord type, grid-free band areas, timing-noise study, repeat and seeds 2, 3); DIAGNOSTIC, no rule changed: PHASE1_PROTOCOL_v1.md |
| F6797AEB47A50D5B | 2026-12-04 21:24 | spec | section 5b after the second independent review: bootstrap interval is skewed (-29 % to +36 %), deterministic margins of "no lift" (block factor 2.6-6.6, no corner of [1/1.5, 1.5]^14), ranges name their run, areas move with the seed; DIAGNOSTIC, no rule changed: PHASE1_PROTOCOL_v1.md |
| 876DE3B6D9E4C8DF | 2026-12-05 11:08 | scripts/oracles | v3: deterministic distance from a lift (whole k=2 block cheaper or dearer on a 0.5 % ladder up to 40, cost ratio k=2/k=1 at equal steps), mixture chord (straight line between two front points, ROC convex-hull argument) and its log-log area inside the attained band, block envelope with its own domain counted apart on the map (behind the slowest front point, above the coarsest error) with a classification check; --reread reads v1-v3; DIAGNOSTIC, measures nothing new: e1d_refinement_sensitivity_pilot.py |
| 0B0DB183238EC0DD | 2026-12-05 11:08 | src/toolkit | oracle v3: mixture chord against its closed form and an independent quadrature, split and unit invariance, own-domain cells counted from the geometry (330 + 42), one cell per extrapolation, classification check trips, lift margin against the closed form 1.005^135 and the end of the ladder (36 tests); 1556 tests: test_e1d_pilot_oracle.py |
| 9AAD0F04ABB2EC05 | 2026-12-05 11:08 | scripts | 17 mutants for oracle v3 (mixture chord 3, own domain 7, lift margin 6, share without a front chord 1), exact-supremum mutant retargeted to the changed line; catalogue 393: mutation_probe.py |
| 8E9AE72D66FFCCD7 | 2026-12-05 11:14 | scripts/oracles | v3, one more field per chord between two blocks: the part of the block-envelope band that lies above the mixture line (area of max(0, ln(envelope / mixture)) in square decades), where a mixture of the two neighbouring front points beats an outcome the envelope would turn; DIAGNOSTIC: e1d_refinement_sensitivity_pilot.py |
| E2B92DA66D940AE7 | 2026-12-05 11:14 | src/toolkit | envelope band above the mixture line against a quadrature of its own, also where a dominated point pulls the envelope below the line (37 tests); 1557 tests: test_e1d_pilot_oracle.py |
| 09910028C2652E93 | 2026-12-05 11:14 | scripts | 2 more mutants for the envelope band above the mixture line (no clamp at zero, wrong sum); catalogue 395: mutation_probe.py |
| 6834551D34C79803 | 2026-12-05 11:19 | spec | section 5b: three more readings of the stored pilot points (oracle v3): lift margin in the oracle, mixture line (37-47 % of the attained band below it; 55-78 % of the block-envelope band between the blocks above it), block envelope with its own domain (96-873 cells per map outside the registered domain); DIAGNOSTIC, no rule changed: PHASE1_PROTOCOL_v1.md |
| 9D050B4BE2DC1E62 | 2026-12-05 11:37 | scripts/oracles | v3 after the independent review: the ladder of the lift margin starts at the measured times (a lifted curve reports factor 1) and keeps its last rung at an exact power of the step; envelope band above the mixture line also for mean times 5, 10, 25 % above the stored medians; docstring says only neighbouring front points are mixed; DIAGNOSTIC: e1d_refinement_sensitivity_pilot.py |
| 89F8ABFA30065D53 | 2026-12-05 11:37 | src/toolkit | review of oracle v3: positive control for a lift when k=2 gets dearer (over the k=2 front), a lifted curve reports factor 1, exact-power limit, front with 13 chords between the blocks, mixture areas against a quadrature of their own, mean-over-median shift (40 tests); 1560 tests: test_e1d_pilot_oracle.py |
| 8A7F4B0EE489DE82 | 2026-12-05 11:37 | scripts | 6 more mutants after the independent review (ladder without the measured rung, rounding at the end of the ladder, lift over k=1 only, dearer never tried, shifted line twice), 2 retargeted to changed lines; catalogue 401: mutation_probe.py |
| EBF2E77C2F43ABF2 | 2026-12-05 11:43 | spec | section 5b after the independent review of the oracle v3 readings: mixtures of neighbouring front points only (3 of 26 fronts are not convex), the share of the block-envelope band above the mixture line depends on mean over median time (55-78 % at 1, 30-50 % at 1.25), a mixture is no meaningful comparison under the registered median; DIAGNOSTIC, no rule changed: PHASE1_PROTOCOL_v1.md |
| BE4F85AB3DAF11A4 | 2026-12-05 21:19 | src/toolkit | ADR-003 E1d decision A (2026-12-05), follow-up: CostAccuracyPoint.mean_wall_time_s, arithmetic mean over the same timed calls as the median (no default); not read by the decision and not in the decision record (_POINT_NOT_IN_RECORD, record format unchanged): phase1_protocol_hex_v3.py |
| DB4FB984930B4AFF | 2026-12-05 21:19 | src/toolkit | mean wall time against hand-computed fixtures (cubic clock: 45 / 279 beside median 37 / 271; six durations over two samples: 126 beside 94), mean not in the decision record (+3 tests): test_phase1_protocol_hex_v3.py |
| 106D5BFAA3D98BD9 | 2026-12-05 21:19 | src/toolkit | oracle v4: the stored mean equals the mean of the raw times under a cubic clock (370 / 2710 beside 274 / 2614), negative control without means fails the checks, mean-over-median summary, reread of a v4 report holds the means (+4 tests); 1567 tests: test_e1d_pilot_oracle.py |
| CB8197A73C8AEF13 | 2026-12-05 21:19 | spec | section 2 table: mean_wall_time_s (added 2026-12-05, not read by any rule, not in the decision record); section 5b amendment 2026-12-05: E1d decided A, oracle v4 stores mean times beside the medians; no rule changed: PHASE1_PROTOCOL_v1.md |
| 1F40651596EFFEFB | 2026-12-05 21:19 | scripts/oracles | v4 (ADR-003 E1d decision A, follow-up): mean_wall_time_s stored per point, per case mean_wall_times (stored, mean over median min/max), check mean_wall_time_stored on every measurement and on rereads of reports that stored means; v1-v3 still rereadable; no reading changed: e1d_refinement_sensitivity_pilot.py |
| 075E672307B77AD4 | 2026-12-05 21:33 | scripts/oracles | v4 after a self-check of its own guard: whether a reread needs the means is decided by the stored report's schema (_MEDIANS_ONLY = v1-v3), not by its points; before, a v4 report with every mean gone was re-read without the check and passed: e1d_refinement_sensitivity_pilot.py |
| BA8970217165C021 | 2026-12-05 21:33 | src/toolkit | reread of a v4 report with every mean gone fails, the same points under a v3 label pass without the check (command path, +1 test); 1568 tests: test_e1d_pilot_oracle.py |
| 18397E1CC19C7973 | 2026-12-05 21:59 | src/toolkit | the record test of the registered steps grid expects every point field except _POINT_NOT_IN_RECORD and asserts that no recorded point carries mean_wall_time_s (decision record format unchanged; found by the full suite): test_phase1_protocol_hex_v3.py |
| FC065D2F67328324 | 2026-12-05 22:31 | scripts/oracles | v4, Codex P2 on #122: every report states mean_wall_times_required; _means_required keeps the requirement of the measurement behind a re-read (v1-v3 and their re-read outputs: no; a direct v4 measurement: always yes, it cannot opt out; re-read output without the field: schema in reread_of decides), so a re-read v3 report stays re-readable: e1d_refinement_sensitivity_pilot.py |
| 960F89C9E449A65F | 2026-12-05 22:31 | src/toolkit | Codex P2 on #122: v3 -> reread -> reread -> reread passes, re-read output without the field falls back to reread_of, a v4 measurement claiming no means and a stripped re-read of a real v4 measurement fail; table of _means_required (+2 tests); 1570 tests: test_e1d_pilot_oracle.py |
| 5834FE99254E9D4A | 2026-12-10 05:37 | scripts/oracles | v5 (2026-12-10): item 10, B3 against the mixture line at the measured mean times (block_envelope_above_mixture_at_measured_means: line through the two front points at their means, counted only where a mixture has that mean time, degenerate line flagged); item 9 hardened after cross-family review 1e3fa243 part 3: which reports may lack means is a closed set of the four committed runs of 2026-12-04 (sha256 of LF bytes), a re-read is exempt only through a reread_of chain verified link by link inside the repository (digest, same measured points, chain limit); its schema label and its own mean_wall_times_required are no longer read; DIAGNOSTIC, no rule changed: e1d_refinement_sensitivity_pilot.py |
| 4364A9EE9B14B9A2 | 2026-12-10 05:37 | src/toolkit | oracle v5: item 10 against the shift by f and a quadrature of its own (also mean below median, degenerate line); the closed set against every report in results/; relabelled and self-claimed exemptions, another measurement behind a real link, wrong digest, missing file, path out of the repository, edited origin, too long a chain all fail; legacy chains pass with CRLF and LF checkouts (+5 tests); 1575 tests: test_e1d_pilot_oracle.py |
| 9FF50B6FE9F41E64 | 2026-12-10 05:37 | scripts | 11 mutants of oracle v5 (item 10: means not read, mask dropped, degenerate line accepted; closed set inverted, unresolved origin accepted, digest, containment and same-measurement checks dropped, CRLF digest dropped, LF normalisation dropped, chain limit widened); catalogue 412: mutation_probe.py |
| 25C205D94B5C4AA2 | 2026-12-10 05:50 | scripts/oracles | v5 after review and CI: item 10 reads a time budget (best mixture of the two front points with mean time <= t, flat behind mean1, the slower point alone where it costs no more on average) instead of exact mean times, so no jump where a mean lies below its median (CI: the 2000 abscissae missed their own quadrature by 2.3e-6 at mean/median 1.25, 0.98); item 11, the lower convex hull of all points at their measured means (ROC convex hull, Provost and Fawcett 2001), B3 band above it per chord between blocks and the hull vertices per case; reread_of links in POSIX form, backslash links resolve, containment by resolve(strict=True) and is_relative_to; DIAGNOSTIC, no rule changed: e1d_refinement_sensitivity_pilot.py |
| EA0EB62B033EC02A | 2026-12-10 05:50 | src/toolkit | oracle v5 after review and CI: item 10 quadrature with the time budget (also the degenerate line, now an area); item 11 hull against closed forms, a hull that starts behind the chord, 75 seeded draws in which it never lies below the pair; a Windows backslash link resolves, symlinks out of the repository and dangling ones fail (+2 tests); 1577 tests: test_e1d_pilot_oracle.py |
| AFD5B7ADD81D83F6 | 2026-12-10 05:50 | scripts | oracle v5 mutants after review: item 10 exact-time mutants replaced by the degenerate flag, containment retargeted to is_relative_to, + backslash link, hull of medians instead of means, collinear vertex kept, hull not cut at the most accurate vertex, hull start not masked; catalogue 416: mutation_probe.py |
| AD0DFF9DE48FA6E0 | 2026-12-10 06:01 | scripts/oracles | v5 after the second CI round: items 10 and 11 integrate over all 2001 abscissae of a chord with both ends (trapezoid; the envelope is evaluated at the two front points too), and the start of the time budget is inserted as a node (_integral_from); before, the interior sum of items 2 and 7, whose integrand vanishes at the ends, missed a mixture reaching below a front point by 3e-5; DIAGNOSTIC, no rule changed: e1d_refinement_sensitivity_pilot.py |
| 09C56746CA9F72BA | 2026-12-10 06:01 | src/toolkit | item 10 equals item 7 at f to 1e-7 (start node against dropped abscissae, O(h^2)), at f = 1 to 1e-12; the hull is never below the pair where the pair's line exists, exact also for the quadrature (54 seeded draws); TestFront 14/14 locally: test_e1d_pilot_oracle.py |
| 91D354FEA3361261 | 2026-12-10 06:01 | scripts | oracle v5: start of the budget ignored, chord ends dropped from the trapezoid (replace the node mask mutant); catalogue 417: mutation_probe.py |
| 5B18CBC61B5C2616 | 2026-12-10 06:14 | scripts/oracles | v5 log line: the area with the budget start inside a cell is returned as a float (was a numpy scalar, printed as np.float64(...) in the stderr summary; the JSON was the same), and the mean-over-median range of all points carries its label; no number changed: e1d_refinement_sensitivity_pilot.py |
| 3F247C7F21451AE8 | 2026-12-10 06:14 | src/toolkit | item 10 area is a float, not a numpy scalar (fails without the fix in 2 of 3 subtests); 1577 tests unchanged: test_e1d_pilot_oracle.py |
| 7ECA6C1A1235B1ED | 2026-12-10 06:27 | scripts/oracles | v5 before merge: items 10 and 11 give the part of the block-envelope band (registered chord .. envelope) above the best mixture, clipped at the registered chord, and apart the area where the mixture lies below the registered chord (mixture_below_registered_area_decades2, mixture_hull_below_registered_at_measured_means_area_decades2); the first v5 draft counted that depth into the band (preview re-read seed 3, torus 16: 6.4 times the band); _area_above_reach -> _band_above_reach; the log line prints the depth of the hull: e1d_refinement_sensitivity_pilot.py |
| 3C300F8344B949AF | 2026-12-10 06:27 | src/toolkit | items 10 and 11 against a quadrature of their own clipped at the registered chord (_band_on_cross_block), the depth below the chord in closed form (ln(9/4) ln 2 / 2), the band part never above the band where the envelope never lies below the chord, the hull never below the pair in either number (seeded draws); TestFront 14/14 locally; 1577 tests unchanged: test_e1d_pilot_oracle.py |
| 0B144F203CC3D41E | 2026-12-10 06:27 | scripts | oracle v5 clipping: band not clipped, depth with the wrong sign, chord ends swapped; hull mutant retargeted to _band_above_reach; 10 affected oracle mutants each KILLED by their named tests; catalogue 420: mutation_probe.py |
| 71FFE4D71E2F636F | 2026-12-10 09:04 | src/toolkit | the four v5 re-reads of 2026-12-10 (26 curves) pinned: each bound and passed, its reread_of chain verified to a v4 measurement, means required, every front (items 2, 7, 10, 11) back from the stored points; TestReread 6/6 locally; 1578 tests: test_e1d_pilot_oracle.py |
| 74ED2509AEF235FC | 2026-12-10 09:09 | spec | 5b amendment 2026-12-10 (ADR-003 E1d, follow-up of decision A; oracle v5; no rule changed): the four runs of 2026-12-04 measured again with mean times (26 curves, errors bit for bit, fronts equal), read with v5 at one commit; mean over median measured; readings (4) mixture line at the measured means and (5) hull of all points, band part clipped at the registered chord, depth apart; shares 49.4-61.8 % / 59.9-75.0 %, run-to-run up to 11.3 points; closed set and verified reread_of chain (review 1e3fa243 part 3): PHASE1_PROTOCOL_v1.md |
| BEDF76408C657F98 | 2026-12-10 10:48 | scripts | baseline names skipped target tests (finding of the v5 full probe: without the optional neuraloperator backend M418 ended SURVIVED after 84 min because its expected test was skipped): _BASELINE_RUN reports whole skips with reasons, baseline_red is red on a skipped expected test, all tests skipped, a failed test or no report; 5 mutants, each KILLED by its named tests; catalogue 425: mutation_probe.py |
| 7C6FCDFD82AFCD0B | 2026-12-10 10:48 | src/toolkit | TestMutationProbeBaseline (+3): baseline verdicts, the real unittest run of the baseline on a fixture module (whole skip, subtest skip, red class, class skip, missing class), check_baseline joins the expected tests of every mutant of a class; 1581 tests: test_hex_timestep_contract.py |
| 078C29E03B27E837 | 2026-12-10 17:30 | src/toolkit | Issue #123: test_every_workflow_numpy_install_is_pinned_alike (every pip install of numpy in .github/workflows pins numpy==2.5.3; positive control >= 6 installs; red on main b447e39 and 2dc22c6 with gate and gino-smoke unpinned); rebased onto 2dc22c6; 1582 tests: test_hex_timestep_contract.py |
| 8A2C128B8130CFE7 | 2026-12-10 17:40 | src/toolkit | Issue #123: test_a_measurement_and_its_rereading writes the report with newline="\n", so the digest it compares is over the bytes it hashed (red under Windows on main b447e39 and 2dc22c6, CRLF; reread_of.sha256 is over the raw bytes); rebased onto 2dc22c6; no test added: test_e1d_pilot_oracle.py |
| EAA3EAC9C3839B5B | 2026-12-10 17:50 | scripts/oracles | Issue #123: --output writes the report with newline="\n", the same bytes on every platform (a re-read hashes them; before, Windows wrote CRLF and the reread_of.sha256 of one report depended on the machine); on top of v5 (2dc22c6), nothing else changed: e1d_refinement_sensitivity_pilot.py |
| 81D6240F4877B174 | 2026-12-10 17:50 | src/toolkit | Issue #123: test_the_written_report_has_the_same_bytes_on_every_platform (main() under a forced Windows line-end translation writes LF bytes equal to the printed text; red without the oracle fix on Linux too); rebased onto 2dc22c6; 1583 tests: test_e1d_pilot_oracle.py |
| 179940AEE20EC78F | 2026-12-10 18:50 | src/toolkit | Codex P2 on #127 (01f658d): the numpy pin guard joins shell continuations into logical commands and reads every -r/--requirement file recursively (missing file = finding); new negative control test_numpy_pin_guard_sees_continuations_and_requirement_files reproduces both Codex cases; 1584 tests: test_hex_timestep_contract.py |
| C470FE081D4BF82F | 2026-12-10 19:40 | scripts | Quella Q2 / E1210-16 H1: tag == sha for every SHA-pinned action (gh api git/ref/tags, annotated tags dereferenced up to 5 levels, git/ref singular = exact ref); verdicts OK/MISMATCH/UNRESOLVED/UNPINNED/NO_COMMENT/UNPARSED, fail-closed, --offline fixture for tests, mode printed with the verdict; live 16/16 OK on d2d4880: verify_action_pins.py |
| FDF0080DABE9CA09 | 2026-12-10 19:40 | src/toolkit | Quella Q2 / E1210-16 H1: offline fixture tests of verify_action_pins (lightweight, annotated, tag of a tag, moved tag, 404, cycle, tree, traversal; the fixture also answers the paths a missing type check or traversal guard would reach, unpinned, no comment, unparsed), every remote action of this repo SHA-pinned with comment, dependabot policy (limit 1..2, cooldown >= 7, groups) with negative controls; 1596 tests: test_actions_supply_chain.py |
| 63007BAEA9FF5B2A | 2026-12-10 20:30 | scripts | Quella Q3 / E1210-16 H2: the local CI chain as data (CHAIN, groups required/gino/evidence) and its parity guard: every run line of every workflow (fail-closed YAML subset reader, logical lines with joined continuations, shell-aware comment and blank handling) must be in the chain with the same working directory, env and matrix values, or in EXCEPTIONS with a reason; stale chain lines and unused exceptions are findings; runner executes each step under bash -e with pip installs turned into pin checks (--install runs them): ci_local.py |
| F4853FDD7F90CCEB | 2026-12-10 20:30 | src/toolkit | Quella Q3 / E1210-16 H2: parity guard on the repo (65 workflow commands, 0 findings) plus negative controls on workflow copies (new step, new line in a block, changed line -> stale, cwd/env/matrix moved and named in the finding, continuation reported as the whole joined command, quoted hash), unsupported constructs raise, PyYAML differential where installed, pin checks, the bash shim verifies instead of installing; 1622 tests: test_ci_parity.py |
| 69C89C94DADE54BF | 2026-12-10 20:30 | src/toolkit | Quella Q3 / E1210-16 H2: _numpy_specs joins continuations with scripts/ci_local.py logical_lines (the same function the CI parity guard uses) instead of its own copy; behaviour unchanged, both numpy guard tests green; 1622 tests: test_hex_timestep_contract.py |
| 01DBFDB0832F09C6 | 2026-12-10 21:10 | src/toolkit | Quella Q4 / E1210-16 H3 (nan-gate-lint R1 at 418): min_val_groups must be an int >= 1 (bool and non-integral numbers TypeError); before, "< 1" let NaN and 2.5 through to a raw slice TypeError and inf silently put all but one trajectory into validation; val_fraction keeps its NaN-safe negated form, now commented: dataset_split_hex_v3.py |
| 375AA9F0CC2734C3 | 2026-12-10 21:10 | src/toolkit | Quella Q4 / E1210-16 H3: min_val_groups NaN/inf/2.5/2.0/np.float64/bool/str/None TypeError (exact type and message at the boundary; a later OverflowError or slice error is a failed assertion, not a pass), 0/-1/np.int64(0) ValueError, boundaries 1, np.int64(4), n-1, n; val_fraction NaN/inf/-inf/bool rejected at the boundary with and without override (message pinned); 1625 tests: test_dataset_split_hex_v3.py |
| AD96D5791901A7A6 | 2026-12-10 21:50 | scripts | Codex P2 x2 on #128 (c4c8dd8): every group runs the commands of its own jobs (JOB_GROUPS; gino gets the GINO smoke, evidence the dcp install; a job without group is a finding); shell_units compares heredoc payloads and multi-line quoted text byte for byte and fails closed on what it cannot split; whitespace-only block scalar lines read as YAML does; --check-parity --workflows DIR: ci_local.py |
| 89045B32B6EBE3CE | 2026-12-10 21:50 | src/toolkit | Codex P2 x2 on #128: CLI tests on workflow copies (group gap in gino and evidence jobs, job without group, heredoc indent/comment/blank-line change, unterminated heredoc exit 2, positive controls), multi-line python -c, shell_units fail-closed cases, PyYAML-measured whitespace-only lines; 1637 tests: test_ci_parity.py |
| 4B244E662A48E57E | 2026-12-11 17:20 | scripts | Codex P2 on #128 (baf2667, :895): chain_interpreter keeps the venv interpreter path (os.path.abspath, no resolve()), so CI_LOCAL_PY and the PATH head stay inside the virtualenv that carries the CI pins; DK-20261211T162438-397d5b186289 2/2 (resolve and realpath mutants killed): ci_local.py |
| 85F92070B5371F7C | 2026-12-11 17:20 | src/toolkit | Codex P2 on #128 (baf2667): test_chain_interpreter_keeps_the_link_path (directory link to a fake venv, junction under Windows) red with resolve()/realpath, green with the fix; test_ci_parity 39/39 locally: test_ci_parity.py |
| 2954518210710424 | 2026-12-18 00:18 | src/toolkit | issue #130: _check_exact_input in the NaN-safe form "not deviation <= band"; finite coefficients of alternating sign 1e308 overflow the mode sum to inf - inf = NaN, "deviation > band" was False for it and only the solver's "u0 must be finite" stopped the field; identical for every finite deviation, so the registered oracle reports (bound to their commits) are unchanged; no oracle or test binds these bytes (provenance reviewed): phase1_protocol_hex_v3.py |
| 6E299A2FC185F629 | 2026-12-18 00:18 | src/toolkit | issue #130: test_non_finite_refined_input_is_refused_by_the_identity_check (overflowing coefficient row refused by the identity check, naming the row; NaN/inf/-inf field refused directly; identical field passes), red with "deviation > band" (+1 test): test_phase1_protocol_hex_v3.py |
| 759BB5A6EA53E173 | 2026-12-18 00:18 | src/toolkit | issue #129: TestEngineNanGates (+7 tests) on the engine loaded by path: min_delta NaN/inf/10**400/bool/str/None/negative refused, finite reals incl. Fraction and numpy accepted, is_better unchanged; non-finite metric refused before any state change and on every rank; GAOT integer fields and latent grid entries int >= 1 (TypeError NaN/inf/2.5/8.0/True, ValueError 0/-1, numpy ints accepted), empty grid, bool/str radii, non-finite coords diameter: test_hex_timestep_contract.py |
| 4397C38D56B905F4 | 2026-12-18 00:18 | scripts | issues #129/#130: 22 new mutants (17 engine guards of #129, the first mutants on src/hexantk_v3.py; 1 identity check of #130; 4 split guards of #128 that had no revert proof) each named with its killing test; M191 retargeted to the NaN-safe form; catalogue 447: mutation_probe.py |
| 65F311FBB5824ABA | 2026-12-18 10:20 | src/toolkit | issue #133: NonFiniteOptimizerStateError and _check_optimizer_state_finite -- with float16 parameters every floating tensor in optimizer.state must be finite after an applied step (Adam/AMSGrad/RMSprop square averages overflow at a finite float32-accumulated norm, the weight freezes silently); state walk _optimizer_state_tensors; the max-abs norm of both checks in the shared _all_finite; no change without float16 parameters: runner_hex_v3.py |
| 0D3302D34705117D | 2026-12-18 10:20 | src/toolkit | issue #133: TestOptimizerStateFinite (+8 tests): overflowing Adam state stops before EMA and any checkpoint, negative control without the check (run finishes, weight frozen), default clip 1.0 with L2 weight decay, RMSprop and AMSGrad, exact at 65504 with empty and nested state tensors, state of a parameter outside the model, state not read without float16 parameters, nested state walk: test_runner_hex_v3.py |
| E27285A8FD4C4844 | 2026-12-18 10:20 | scripts | issue #133: 10 new mutants on the optimizer state check, each named with its killing test; M165 retargeted to the shared _all_finite; catalogue 457: mutation_probe.py |
| AAE4DAAC0FF5C899 | 2026-12-18 10:20 | spec | v1.8 (issue #133): optimizer state check with float16 parameters in section 3.7, why a clip threshold is not sufficient (L2 weight decay), measured cost, limits: DDP_RUNNER_v1.md |
| 2EE68891028C0457 | 2026-12-18 13:40 | src/toolkit | issue #133 second round: _check_resumed_state_finite -- right after loading a resume checkpoint, weights, EMA weights and every optimizer state tensor of every dtype must be finite (an inf float32 state resumed and froze its weight; load_state_dict casts a finite float32 state above 65504 to inf in float16 parameters); shared helpers _optimizer_state_entries and _non_finite_state_labels: runner_hex_v3.py |
| 5D058D0851A06EE7 | 2026-12-18 13:40 | src/toolkit | issue #133 second round: TestResumeStateFinite (+5 tests, 4 red and 1 error against 523568c): inf float32 state refused before any step, negative control without the check (resumed weight frozen, run finishes), float32 1e5 cast to inf in float16, NaN weight and -inf EMA weight named, clean checkpoint and empty tensors pass: test_runner_hex_v3.py |
| 804B250A652EC11E | 2026-12-18 13:40 | src/toolkit | issue #133 second round: +2 tests in TestWorldSizeOne (gloo, world size 1): the float16 state error stops a DDP run before any checkpoint; a non-finite state in the resume checkpoint is refused inside the agreed resume: test_ddp_hex_v3.py |
| 6589B1D6F2EF925F | 2026-12-18 13:40 | scripts | issue #133 second round: 7 new mutants on the resume check (call, opt-out, EMA, empty filter, weight gate, state gate, names), M170/M172 retargeted to the shared helpers; catalogue 464: mutation_probe.py |
| 72DA2D2CC42CF17A | 2026-12-18 13:40 | scripts | new: cost of the runner's finiteness checks against a full training step (10.5M-parameter MLP, Adam, float32 and float16, median and IQR), and two alternative exact formulations; refuses a degenerate network (denormal or dead activations), flushes denormals: bench_finite_checks.py |
| 5F221785625D72CD | 2026-12-18 13:40 | spec | v1.9 (issue #133 second round): resume checks the loaded state for finiteness (section 6), measured cost by script, sticky-state option for the owner, DDP evidence (sections 3.7, 6): DDP_RUNNER_v1.md |
| E3397D11E1D85A0B | 2026-12-18 14:10 | src/toolkit | issue #133 third round: the resume check also covers running_mean/running_var of normalisation layers (model and EMA; a NaN running_mean resumed and trained on, EMA validation val_loss=nan), helper _norm_running_stats; other buffers stay unchecked (-inf masks are legitimate): runner_hex_v3.py |
| 9C79A0E4BECDFC8E | 2026-12-18 14:10 | src/toolkit | issue #133 third round: +2 tests in TestResumeStateFinite (NaN running_mean/running_var of model and EMA refused, a -inf mask resumes and the EMA validation stays finite; selection without tracking and without lazy layers): test_runner_hex_v3.py |
| 1AF3937F9B02DFDB | 2026-12-18 14:10 | src/toolkit | issue #133 third round: buffer entries with a +/-inf on either side get the exact EMA (torch's lerp turned a -inf mask NaN on the second update); finite values bitwise torch's, parameters left to torch: ema_hex_v3.py |
| F319996B592DCD62 | 2026-12-18 14:10 | src/toolkit | issue #133 third round: TestInfiniteBuffers (+8 tests, 8 red without the fix): mask stays -inf, negative control with plain torch, finite values bitwise, mixed infinities exact, decay 0 and 1, parameters left to torch, replaced buffers recognised, use_buffers=False: test_ema_hex_v3.py |
| 99A310B6BB7905BB | 2026-12-18 14:10 | scripts | issue #133 third round: 17 new mutants (6 on the running-statistics check, 11 on the exact EMA of infinite buffer entries), each named with its killing test; catalogue 481: mutation_probe.py |
| 45E98624F4BF7F9E | 2026-12-18 14:10 | scripts | schema v2: adds one EMA update (create_ema_model with the exact infinite-buffer rule) against plain torch, the model carries a 458 x 458 causal -inf mask buffer; sanity records that the mask stays -inf and plain torch turns it NaN: bench_finite_checks.py |
| 22879600B1CD7C00 | 2026-12-18 14:10 | spec | v1.9 third round (before merge): resume also checks the running statistics of normalisation layers (section 6), EMA of infinite buffer entries with measured cost (section 5): DDP_RUNNER_v1.md |
| 0A571490E6AD93C7 | 2026-12-18 15:50 | src/toolkit | Codex P2 on #135: the mid-epoch rank buffers (broadcast_buffers=False), copied over the checked state at the start of the interrupted epoch, must carry finite normalisation statistics, checked inside the agreed resume: runner_hex_v3.py |
| 5D69863C5674054B | 2026-12-18 15:50 | src/toolkit | Codex P2 on #135: world-1 test (NaN running_var in the rank buffers refused, clean record resumes, opt-out goes on) and 2-rank scenario nan_rank_buffer_on_rank1 (rank 1 NonFiniteParameterError, rank 0 PeerRankError; both finished before): test_ddp_hex_v3.py |
| DFC7AC50A00A0BAD | 2026-12-18 15:50 | scripts | Codex P2 on #135: 4 new mutants on the rank-buffer statistics check (opt-out both ways, empty selection, no finiteness filter); M166 retargeted to a unique site; catalogue 485: mutation_probe.py |
| E170E539B5A117C2 | 2026-12-18 15:50 | spec | v1.9 (Codex P2 on #135): section 6 names the check of the rank-local buffers' normalisation statistics and its 2-rank evidence: DDP_RUNNER_v1.md |
| F64D2D21E3793F66 | 2026-12-18 15:50 | spec | v1.1 (issue #133, Codex P2 on PR #135): finite normalisation statistics in the rank buffers, else NonFiniteParameterError inside the agreed resume: MID_EPOCH_RESUME_v1.md |
| D51947C2CC1464EF | 2026-12-21 19:56 | src/toolkit | new (spec/ABSTAIN_GATE_v1.md): split-conformal ABSTAIN gate for surrogate answers, numpy only; exact rank k = ceil((n+1)(1-alpha)) from a Fraction alpha (str = decimal), refused when k > n (no fallback to the maximum); calibration on group maxima of one combined score (components scaled on the reference split) or on one_sample_per_group (per-sample guarantee); per-row reasons non_finite / hard_reject / unknown_stratum / novelty, conformal p-values (accept <=> p > alpha), Mondrian strata, robust planning of the group count (sawtooth), exact k-NN with PhysicsNeMo 2.3.0 KNNScorer semantics in bounded blocks (+inf for a bad row instead of a batch error), group leakage checks reference/calibration/test, AURC as the mean over tie orders (E-AURC >= 0), per-stratum selective report, record with float hex and re-checked rank/threshold; corrected form of section 3.5 of the input of 2026-12-21: abstain_gate_hex_v3.py |
| 7F51A47205191296 | 2026-12-21 19:56 | src/toolkit | new: 52 tests incl. the exact exchangeability oracle (of n+1 groups exactly k accepted, singletons and groups), input-rule regressions (quantile 'higher' one rank too high, min(1.0) below n_min), conditional validity against the exact binomial tail and the sawtooth, k-NN against brute force and blocking, magnitude blind spot of normalize=True, leakage, one sample per group, Mondrian, AURC tie orders and the E-AURC (0,1,1) regression, tampered records; 100 % branch coverage of the module: test_abstain_gate_hex_v3.py |
| 4D3B43540E08A4C1 | 2026-12-21 20:06 | spec | new v1.0 PROPOSED (not part of the preregistration): conformal ABSTAIN gate contract -- guarantee and its conditions, calibration protocol (group maxima or one sample per group), decision reasons, Mondrian, planning table, per-stratum evaluation, input check D1-D9 with measured evidence, open owner decisions: ABSTAIN_GATE_v1.md |
| 21A3628A6E934327 | 2026-12-21 19:56 | scripts | ABSTAIN gate: 21 new mutants (M486-M506), one per guarantee-bearing line, several putting back the input's section 3.5 defects (min(k, n), quantile rank, sample-level calibration, leakage checks off, block-closing AURC), each named with its killing tests; catalogue 506: mutation_probe.py |
| 052E3042CBBA2A30 | 2026-12-21 19:56 | scripts/oracles | new: input check of the ABSTAIN gate (2026-12-21): A PhysicsNeMo 2.3.0 KNNScorer executed from the wheel's distance.py (parity, batch error on one NaN row), B input threshold rule vs exact rank with torch.quantile, C sample-level vs group-max vs one-sample-per-group calibration (Monte Carlo), D union with a reference box, E normalize=True magnitude blind spot: abstain_gate_input_check_oracle.py |
| 81DAC3AA60CD92F2 | 2026-12-21 21:10 | src/toolkit | GPT review of #138: a float alpha is read as its shortest round-trip decimal (repr, 0.3 = 3/10) instead of its binary value, so a config or JSON float gives the decimal's rank, agrees with Q-Forge and the record states that decimal; the binary reading was one rank higher in 256 of 19 800 percent-grid cases: abstain_gate_hex_v3.py |
| 9B40D5A50BE365A9 | 2026-12-21 21:10 | src/toolkit | GPT review of #138: test_float_alpha_is_read_as_its_shortest_decimal replaces the binary-value test, incl. the percent grid alpha 1..99 %, n 1..200 against the exact decimal rank (374 refusals): test_abstain_gate_hex_v3.py |
| FD7CF9BF2CED9EE7 | 2026-12-21 21:10 | spec | v1.0 PROPOSED (GPT review of #138): section 2 reads a float alpha as its shortest decimal, with the measured cost of the binary reading: ABSTAIN_GATE_v1.md |
| 64FE175437B0DC12 | 2026-12-21 21:10 | scripts | GPT review of #138: M488 now puts the binary reading of a float alpha back (Fraction(as_float)), killed by test_float_alpha_is_read_as_its_shortest_decimal; catalogue 506: mutation_probe.py |
| 997D636A7B6E2160 | 2026-12-21 21:14 | spec | v1.0 PROPOSED (Systemaudit variant of 2026-12-21 20:29): section 5 adds the optional warn level from the conformal p-value (abstain + warn <= alpha_warn without new calibration) and the caller's feature contract (schema names, order, units, version checked before scoring, mismatch never a novelty score): ABSTAIN_GATE_v1.md |
| 63FF2A2FBF64A048 | 2026-12-21 21:14 | scripts/oracles | part F: the Systemaudit variant (k-NN threshold quantile(leave-one-out reference scores, 0.99) * 1.5, max over a building's rows) against the gate on grouped synthetic data, incl. the leave-one-out optimism with siblings as neighbours: abstain_gate_input_check_oracle.py |
| 482D1FAFD9CAC0AC | 2026-12-21 22:22 | spec | v1.0 PROPOSED: section 9 adds the Systemaudit variant V1-V4 with the measured numbers of oracle part F (leave-one-out optimism 4.54 % against 1 %, factor 1.5 gives 1.62 % per building without a stated alpha) and what is kept: ABSTAIN_GATE_v1.md |
| 1D01EB2182D5A685 | 2026-12-23 00:05 | src/toolkit | hardening after two reviews of #138 at cd6a9da: record_digest over a closed key set (accidental change, not forgery), scorer settings (required scorer=, KnnScorer with k / normalize / reference SHA) and Mondrian stratum bound in the record and checked by decide / decide_mondrian / from_split_record, contract checked on every construction, one _decision for both deciders that accepts only on a true s <= tau, p-values rounded so that p > alpha <=> accept, NaN p and threshold for every non-statistical abstention, masked entries refused; external patch taken over: independent split check, partial / duplicate / overlapping labels, empty Mondrian input, overflow-safe risks, group coverage: abstain_gate_hex_v3.py |
| 7E5FC0826117A5DD | 2026-12-23 00:06 | src/toolkit | 94 tests (+42): record binding, scorer binding, decision orientation, warn-level recipe of the spec, masked input with negative controls, tampered records resealed so that the named check refuses them, external audit tests (the blind rounding test replaced); 100 % branch coverage of the module: test_abstain_gate_hex_v3.py |
| 6CB90518894C42D7 | 2026-12-22 23:58 | spec | v1.0 PROPOSED: scorer statement (section 4), agreement of all public fields and the warn level by decisions (section 5), stratum binding (6), group coverage (8), D5 wording, KnnScorer (10), record digest with its limits and the split check (11): ABSTAIN_GATE_v1.md |
| 3A10D4F15AC5A7BA | 2026-12-22 23:53 | scripts | M491, M493, M495 and M501 retargeted to the hardened ABSTAIN gate; catalogue 506: mutation_probe.py |
| 9CFB33C58FEB1592 | 2026-12-22 23:56 | scripts/oracles | calls the gate with KnnScorer; parts B-F reproduce the committed numbers, except the torch counter without torch: abstain_gate_input_check_oracle.py |
| 6ECA59D8CB85254A | 2026-12-23 00:19 | src/toolkit | third review of #138 (2026-12-23): from_dict / from_split_record take expected_record_digest (kept digest, constant-time comparison: a resealed record is refused); k-NN kernel in a fixed order of summation (features one after another, the k nearest exactly with math.fsum; blocks of at most 2^16 distances), bit-equal for every block size and partition order; KnnScorer prepares its reference once in one pass: abstain_gate_hex_v3.py |
| 5D0E21AF96616D6C | 2026-12-23 00:18 | src/toolkit | 98 tests (+4): kept digest against a resealed forgery, scores bit-equal to plain Python floats in the stated order, mean independent of the order np.partition returns, KnnScorer prepares its reference once; blocking test bit for bit; 100 % branch coverage of the module: test_abstain_gate_hex_v3.py |
| B98570F21370C496 | 2026-12-23 00:02 | src/toolkit | TestMutationProbeBytecode: two same-size mutants written within one second are each judged on their own code (stale-bytecode regression of the probe, negative control in the gate log 2026-12-23): test_hex_timestep_contract.py |
| F954C6CA41A30121 | 2026-12-23 00:22 | spec | v1.0 PROPOSED: kept digest and Python canonical JSON vs RFC 8785 (section 11), many queries: group p as the smallest sample p, BH across groups (section 5), fixed order of summation and measured cost table (section 10), references: ABSTAIN_GATE_v1.md |
| 321D5ED94110864D | 2026-12-23 00:19 | scripts | stale bytecode fixed (PYTHONDONTWRITEBYTECODE and the module's .pyc dropped around each mutant); +23 mutants M507-M529 for the owner's hardening and the k-NN kernel; catalogue 529: mutation_probe.py |
| DB441D22E9C98D14 | 2026-12-23 00:16 | scripts | new: cost of the ABSTAIN gate and of exact k-NN (numpy kernel vs the PhysicsNeMo torch kernel vs cdist matrix product, peak memory, KnnScorer construction and single-query latency, calibrate / decide / Mondrian / record round trip): bench_abstain_gate.py |
| 716D2D0377914021 | 2026-12-23 00:48 | src/toolkit | reviews of #138 by Equalita (N1-N4) and Gemini (HX138-F1/F3/F4), 2026-12-23: array inputs as base ndarrays with masks refused also behind __array__ (_plain_array), str labels and strata by their characters (str.__str__, int labels by value), every Mondrian gate names its stratum under its canonical key (duplicate keys refused), decide(stratum=) refuses rows of another stratum, alpha also strictly inside (0, 1) as a float; fast paths for plain floats and str strata: abstain_gate_hex_v3.py |
| D2090019BCA74B30 | 2026-12-23 00:46 | src/toolkit | 103 tests (+5): mask behind __array__ (scores, nested, rows, hard_reject, combined, query) and an ndarray subclass with its own <=, str Enum / IntEnum / int labels, every Mondrian gate named and decide(stratum=), gates of another reference refused, alpha that rounds to 0 or 1 as a float; Mondrian call sites name their gates: test_abstain_gate_hex_v3.py |
| 2F2CEE68B6FCC476 | 2026-12-23 00:51 | spec | v1.0 PROPOSED: label rule for str Enum / IntEnum (section 2), masks behind __array__ and base arrays (section 4), float alpha strictly inside (0, 1) and abstain as the decision (section 5), every Mondrian gate named, decide(stratum=) (section 6), cost of the stricter intake (section 10), what the record does not see incl. stratum and test groups (section 11): ABSTAIN_GATE_v1.md |
| 578B86EAE8D2EBD0 | 2026-12-23 00:45 | scripts | +10 mutants M530-M539 for the review fixes of Equalita and Gemini (mask recheck, element conversion, base array, str.__str__ twice, named gate, decide stratum, duplicate keys, reference comparison, float alpha); M524 retargeted; catalogue 539: mutation_probe.py |
| 31EA99CA7365FDB2 | 2026-12-23 01:03 | src/toolkit | review of #138 by GPT (HX-01, 2026-12-23): every construction (dataclasses.replace included) copies the fields into immutable plain values before the contract check (tuples of float / str / int, frozensets of str, Fraction; bool and non-real values, non-str labels refused), the arrays of a GateDecision are read-only: abstain_gate_hex_v3.py |
| F058301D88EC48A6 | 2026-12-23 01:02 | src/toolkit | 104 tests (+1): a list or set passed in and changed later cannot change the gate (scales, maxima, names, group sizes, labels, plain types, refused inputs); the fields of a decision are read-only: test_abstain_gate_hex_v3.py |
| 91F0D332034BA53A | 2026-12-23 01:04 | spec | v1.0 PROPOSED: section 11 -- fields copied into immutable values on every construction (GPT HX-01), read-only decisions, cost of the copies: ABSTAIN_GATE_v1.md |
| 4263AF71CE58C612 | 2026-12-23 01:03 | scripts | +6 mutants M540-M545 for GPT HX-01 (freezing loop, scales, maxima, reference labels, bool check, read-only decision); catalogue 545: mutation_probe.py |
| E6754D92E9AC4FC8 | 2026-12-23 04:20 | src/toolkit | TestRealCommit decides in setUpClass instead of an import-time skipUnless: PR #91 was squash-merged, its pinned commit 1a54cd8 is reachable only from refs/pull/91/head, so no clone carried it and the class skipped in every CI run under the wrong reason "shallow checkout"; HEXANTK_REQUIRE_PR91_COMMIT=1 (CI) turns a missing object into a failure, any value but unset/0/1 is refused; +5 tests (TestPr91ReplayIsRequiredInCi: accepted values, present/missing commit in both modes, the class red instead of skipped, every workflow job that runs the toolkit suite fetches the commit and requires it, derived from the workflow files): test_r5_real_pr91_replay.py |
| B2C34191726DDF42 | 2026-12-23 04:20 | src/toolkit | negative control "new line inside a block": the toolkit step now carries HEXANTK_REQUIRE_PR91_COMMIT=1, so the reported key names that env (guard red as before): test_ci_parity.py |
| 66B0049C8A644FA4 | 2026-12-23 04:20 | scripts | chain mirrors ci.yml / gino-smoke.yml: new step "tests: fetch the real PR #91 commit for the R5 replay" (git fetch --no-tags origin 1a54cd8..., no --depth: it would graft the commit and make a full local clone shallow) and HEXANTK_REQUIRE_PR91_COMMIT=1 on the toolkit unit tests: ci_local.py |
| F7EF881B07804ED0 | 2026-12-23 23:00 | scripts | new: every operator mutant of one toolkit module from the syntax tree (compare, boolean, arith, const, branch, raise, call, return), run in throw-away copies of the repo by forked or fresh interpreters; KILLED / UNLOADED / TIMEOUT / SURVIVED apart, no score as a gate: operator_mutants.py |
| 235C57E042977084 | 2026-12-23 23:01 | scripts | six gaps of the probe closed (byte-exact restore, SIGTERM restores, time limit per class, overlapping sites, baseline needs a real success, a class that cannot be loaded is INVALID), kills by ERROR only marked; +17 mutants (10 probe, 5 operator_mutants, 2 ABSTAIN gate); catalogue 562: mutation_probe.py |
| 1633F5FAC59FFEB3 | 2026-12-23 22:57 | src/toolkit | two defects of the input check: alpha given as a string with a huge exponent (1e999999999) built the integer before the refusal, an int beyond binary64 (10**400) raised a raw OverflowError; both are GateContractError now: abstain_gate_hex_v3.py |
| 12DE9452E4086856 | 2026-12-23 23:00 | src/toolkit | new: 12 tests of scripts/operator_mutants.py (every operator class, what is left alone, byte offsets, verdicts, a whole run forked and fresh on a throw-away repo, red baseline): test_operator_mutants.py |
| 195B4834E032FF8A | 2026-12-23 23:12 | src/toolkit | 115 tests (+11): the two defects and the gaps found by operator_mutants (68 -> 31 survivors): test_abstain_gate_hex_v3.py |
| 3284A6166FA31759 | 2026-12-23 22:51 | src/toolkit | gaps found by operator_mutants (23 -> 3 survivors): test_dataset_split_hex_v3.py |
| 20020C943D82FDB9 | 2026-12-23 22:49 | src/toolkit | gaps found by operator_mutants (4 -> 0 survivors): test_ema_hex_v3.py |
| 9F635975ED27DDFC | 2026-12-23 22:57 | src/toolkit | gaps found by operator_mutants (73 -> 22 survivors): complete mode basis against enumeration, spectral decay as an exponent, digests recomputed field by field: test_heat_operator_task_hex_v3.py |
| 6DD65002AEFB0AA3 | 2026-12-23 23:23 | src/toolkit | gaps found by operator_mutants (83 -> 46 survivors, one more closed after the count): symmetry on edges into node 0, non-finite residual at each stage, stagnation after 50 checks, last iterate of V2, named refusals: test_hex_fv_solver_hex_v3.py |
| 37C8F78CABA875C3 | 2026-12-23 23:44 | src/toolkit | TestMutationProbeEvidence: byte-exact restore, SIGTERM, endless mutant with a child process, overlapping sites, unloadable class, ERROR-only kills; baseline verdicts for expected failures: test_hex_timestep_contract.py |
| B96387F467D119B6 | 2026-12-23 22:49 | src/toolkit | closed forms for the gaps found by operator_mutants (20 -> 1 survivor): test_linear_baseline_hex_v3.py |
| 24DE33DCFD356CE1 | 2026-12-23 22:58 | src/toolkit | gaps found by operator_mutants (29 -> 6 survivors): first model that is nonlinear in its parameters, finite-difference points and error scale, registered tolerances: test_param_ntk_hex_v3.py |
| 8EBB8EB967FAE13C | 2026-12-23 22:49 | src/toolkit | closed forms, scenario limits and main() for the gaps found by operator_mutants (45 -> 5 survivors): test_phase1_envelope_hex_v3.py |
| 208F5B86F2797F86 | 2026-12-23 23:08 | src/toolkit | gaps found by operator_mutants (107 -> 18 survivors): whole budget in closed form incl. the sign of both headrooms, every range, the radius survey's source, each byte pin alone: test_preapproval_pr91_contract_v2.py |
| CF63974678C62F20 | 2026-12-23 22:50 | src/toolkit | gaps found by operator_mutants (70 -> 5 survivors): one missing piece of evidence at a time never reaches VERIFIED, field contracts, observed order: test_reference_spec_hex_v3.py |
| 6B95B8CDC34F9F11 | 2026-12-23 23:08 | src/toolkit | gaps found by operator_mutants (49 -> 4 survivors): every refusal by name, normalised and frozen records, strict floor boundary: test_stress_hex_v3.py |
| B11054250B71196B | 2026-12-24 07:15 | scripts | kills by ERROR only name the exception that ended the test (an incidental crash is no proof that the rule is tested); +11 mutants for this and for gaps in metrics, checkpoint, resume, NTK trajectory and spectral audit; catalogue 573: mutation_probe.py |
| 7BF14EB12F2B229B | 2026-12-24 06:40 | src/toolkit | TestMutationProbeEvidence: a crash is named by the exception that ended the test, the last one of a chain: test_hex_timestep_contract.py |
| 257BB436C77E814E | 2026-12-24 06:51 | src/toolkit | gaps found by operator_mutants (92 -> 8 survivors): nRMSE and H1 nRMSE against an independent calculation, zero-reference policies, strict thresholds, digest of the spec from hand-written JSON, every refusal by name: test_benchmark_hex_v3.py |
| 51015DBA6F2809FD | 2026-12-24 07:05 | src/toolkit | gaps found by operator_mutants (99 -> 12 survivors): best.pt never unpickles objects, content synced before the rename, pin republished after a durability error, every refused restore says False, manifest field by field, no descriptor left open: test_checkpoint_integration_hex_v3.py |
| 7A58D05DA35DF97A | 2026-12-24 06:49 | src/toolkit | gaps found by operator_mutants (8 -> 0 survivors): the seed of every worker and generator: test_dataloader_utils_hex_v3.py |
| 16014D32BCED854C | 2026-12-24 07:04 | src/toolkit | gaps found by operator_mutants (64 -> 8 survivors): byte layout of every digest written out a second time, exact metadata limits, tied parameters, private read-only basis: test_ntk_trajectory_hex_v3.py |
| BA4E334875FCE4F5 | 2026-12-24 06:40 | src/toolkit | gaps found by operator_mutants (16 -> 2 survivors, both in an unreachable branch): exact arguments passed to the model, GINO shapes, named refusals: test_operator_adapter_hex_v3.py |
| CEE20C0331D5604D | 2026-12-24 06:55 | src/toolkit | gaps found by operator_mutants (17 -> 1 survivors): EMA weights and GradScaler state really restored, CUDA states with mocks, strict default, nested directories: test_resume_utils_hex_v3.py |
| 18DFB2F9950B6E59 | 2026-12-24 07:04 | src/toolkit | gaps found by operator_mutants (61 -> 21 survivors): closed-form metrics of small matrices, exact budgets, inclusive verdict limits, overflow refused where it happens: test_spectral_audit_hex_v3.py |
| 894FA156E4FED579 | 2026-12-24 06:44 | src/toolkit | gaps found by operator_mutants (5 -> 1 survivors): missing file, only refused global starts the whitelist attempt: test_warmstart_utils_hex_v3.py |
| 03520826CD064E71 | 2026-12-24 07:25 | scripts | defects found by the independent review: Ctrl+C or SIGTERM stops the test processes with their children and removes the copies, a time limit in --fresh mode stops the children too; augmented assignments (x += y) are mutated as well: operator_mutants.py |
| 792260221F65640B | 2026-12-24 07:36 | scripts | a signal during the restore waits for its end (it could leave the source file empty), Ctrl+C handled like SIGTERM; +4 mutants for the review findings; catalogue 577: mutation_probe.py |
| 3663430BCDE1ADA5 | 2026-12-24 07:25 | src/toolkit | a refused int or Fraction of more than 4300 digits is a GateContractError: the message itself raised ValueError: abstain_gate_hex_v3.py |
| 136ABC0B8C275C07 | 2026-12-24 07:25 | src/toolkit | 14 tests (+2): no process and no copy left behind after a time limit, Ctrl+C or SIGTERM, forked and fresh; augmented assignments: test_operator_mutants.py |
| 830E8F6CDCE93C89 | 2026-12-24 07:24 | src/toolkit | 116 tests (+1): refusals of numbers too long to print; 27 survivors of operator_mutants at this state: test_abstain_gate_hex_v3.py |
| 5B6443A8B6240214 | 2026-12-24 07:25 | src/toolkit | TestMutationProbeEvidence: a signal during the restore; the endless mutant starts a child only where process groups exist: test_hex_timestep_contract.py |
| 22CFE983B90A7A97 | 2026-12-24 07:49 | src/toolkit | a failed subtest stops the processes it left before the next one forgets their ids: test_operator_mutants.py |
| 77DAC671633B7C61 | 2026-12-24 14:38 | scripts | 613 mutants (+36): the defects of 2026-12-24 second part, the selection of operator_mutants; a red baseline names the failed tests: mutation_probe.py |
| DF974BE440C808B4 | 2026-12-24 12:51 | scripts | runs only the tests that can notice a mutant (recorded per test; processes, source readers and import lines count for all), a kill needs the same tests green without the mutant, survivors printed at once, --recheck, --all-tests: operator_mutants.py |
| B2B7DD235AB5ABF1 | 2026-12-24 13:43 | spec | v1.10: warm-up scales the rate only for the step, spike baseline follows a lasting rise, max_replay_capsules, capsule context as data, prediction and target of one shape, weights_only read-back before a checkpoint is replaced, batch samplers that shuffle by themselves (set_epoch, generator), ReduceLROnPlateau refused: DDP_RUNNER_v1.md |
| 967661FFDD8815A1 | 2026-12-24 12:02 | spec | note: the registered recipe has warmup_steps=0 and is not affected by the warm-up defect: GINO_TRAINING_PHASE1_v1.md |
| 580E45DAF66B6D85 | 2026-12-24 13:39 | spec | v1.2: the resume record carries the unscaled learning rate and the generator of a batch sampler: MID_EPOCH_RESUME_v1.md |
| 6A196014B4AA4D20 | 2026-12-24 12:53 | spec | note: C6 and C7 of the heat study refuse divergence: REFERENCE_CASES_HEX_PHASE0B_v1.md |
| 7416F64CF094459F | 2026-12-24 12:53 | spec | v1.1: monotone convergence, not divergence, on both triplets (C6, C7); numbers stored as Python numbers: REFERENCE_CASE_HEX_HEAT_TRI_v1.md |
| 8A0098B14C0988CF | 2026-12-24 12:13 | src/toolkit | best.pt and last.pt are read back with weights_only=True before they replace the older file; min_delta stored as float: checkpoint_integration_hex_v3.py |
| 259FDD84B0F37351 | 2026-12-24 11:54 | src/toolkit | docstring only: what the runner records with a signature: failure_signature_hex_v3.py |
| 89381675B25A5511 | 2026-12-24 12:53 | src/toolkit | a diverging sequence is no monotone convergence (C6) and has no asymptotic range (C7); config numbers stored as Python numbers: reference_case_hex_v3.py |
| 2E36CE41E76BFE38 | 2026-12-24 14:37 | src/toolkit | warm-up rate only for the step, spike baseline follows a lasting rise, bounded replay capsules with the context as data, prediction and target of one shape, set_epoch and generator of a batch sampler (a shared one keeps its old name), ReduceLROnPlateau refused at construction: runner_hex_v3.py |
| D59729CCD33D70ED | 2026-12-24 12:15 | src/toolkit | read-back before replacement, NumPy min_delta: test_checkpoint_integration_hex_v3.py |
| BE407E6D80BEF3E1 | 2026-12-24 14:33 | src/toolkit | survivors of operator_mutants: digest encoding written out, every part of the behaviour guard, RNG state without a cached gaussian, NCCL device, partition of one sample: test_ddp_hex_v3.py |
| AF3543688CEA0ECE | 2026-12-24 11:55 | src/toolkit | new: the module had no tests of its own: test_failure_signature_hex_v3.py |
| 9815696D4F82F817 | 2026-12-24 12:02 | src/toolkit | survivors of operator_mutants: limits, messages, dtypes: test_gino_adapter_hex_v3.py |
| 7CC330039EB42322 | 2026-12-24 12:57 | src/toolkit | survivors of operator_mutants: recipe defaults and digest written out, limits, eval mode of the selection metric: test_gino_training_hex_v3.py |
| 9E03695BF162202D | 2026-12-24 12:35 | src/toolkit | a red baseline of the mutation probe names the failed tests: test_hex_timestep_contract.py |
| 296B0AE39EC53095 | 2026-12-24 14:23 | src/toolkit | learning rate inside the warm-up, batch samplers that shuffle by themselves, every field of the record at its limits: test_mid_epoch_resume_hex_v3.py |
| 5E42762599FD925F | 2026-12-24 12:55 | src/toolkit | test selection, kills by order, processes started outside the tests, survivors of a stopped run, recheck: test_operator_mutants.py |
| 8FE32772550461B9 | 2026-12-24 12:53 | src/toolkit | divergence, oscillation and asymptotic range on both triplets, survivors of operator_mutants: test_reference_case_hex_v3.py |
| D42BACD4EEA7D322 | 2026-12-24 14:37 | src/toolkit | warm-up, spike baseline, replay capsules, shapes, configuration limits and digest, AMP mode, loader generators, adapter context, what a resume restores and says: test_runner_hex_v3.py |
| A0BB92D5BF9945AF | 2026-12-24 20:43 | spec | v1.11: torch's wrapper is admitted on a class that only inherited the wrapped method: DDP_RUNNER_v1.md |
| CCF532F44FD694C8 | 2026-12-24 20:43 | scripts | 618 mutants (+5): torch's wrapper on a class that inherits the method: mutation_probe.py |
| 118AD8759AE78AC2 | 2026-12-24 20:43 | src/toolkit | AdamW after torch.compile no longer refused (torch 2.12.1 adds _init_group to a class that inherits it): runner_hex_v3.py |
| 973BB50B5BA08BA6 | 2026-12-24 20:43 | src/toolkit | wrapper of the inherited method admitted, of a foreign or overridden function refused; every optimizer after torch.compile: test_ddp_hex_v3.py |
| AE6A0FE2AE9080DB | 2026-12-25 08:06 | scripts | refuses python -O and an empty doctest run (the selftests are assert statements): engine_gate.py |
| 0160DC8F0BE8AEE8 | 2026-12-25 12:57 | scripts | 715 mutants (+97): runner v1.12, gate scripts, engine, phase1_protocol, operator_mutants --explain, local chain: mutation_probe.py |
| 239470CB1F3732AE | 2026-12-25 12:30 | scripts | takes any file of the repository by its path from the root; --explain measures what the tests received from each survivor (values and arguments, noise masked part by part): operator_mutants.py |
| A5FDD597D5E58737 | 2026-12-25 07:59 | scripts | parse_toolkit_rows removed (no caller): verify_sources.py |
| 363D7C7CF49C1DA4 | 2026-12-25 08:01 | spec | v1.12: compile before import, stance held by effect, dynamo cache and containers checked, LBFGS, SparseAdam and sparse gradients refused: DDP_RUNNER_v1.md |
| 7F13F0111ADCA28B | 2026-12-25 08:03 | spec | v1.6: under torch 2.12.1 gloo takes the complex weights; decision unchanged: GINO_TRAINING_PHASE1_v1.md |
| 873C7ADDDFDA8C7A | 2026-12-25 07:48 | src/toolkit | v1.12: compile before import, stance held by effect, dynamo cache and containers checked, LBFGS, SparseAdam and sparse gradients refused: runner_hex_v3.py |
| 10541F070FA34583 | 2026-12-25 09:27 | src/toolkit | survivors of operator_mutants in verify_action_pins: test_actions_supply_chain.py |
| C11241A6CD4F3062 | 2026-12-25 10:47 | src/toolkit | --explain: the number of timesteps of a forecast-only run is asserted: test_benchmark_hex_v3.py |
| 952D41CC22C04BEF | 2026-12-25 12:48 | src/toolkit | the local chain is run by a test for the first time (exit code, selection, environment), each refusal of the workflow reader by its own reason: test_ci_parity.py |
| C96C2B7B1822A7B9 | 2026-12-25 07:52 | src/toolkit | compile before import, stances, foreign dynamo cache, foreign containers: test_ddp_hex_v3.py |
| 699D9250AF899A53 | 2026-12-25 12:34 | src/toolkit | new: tests of the engine, of what its _raw checkpoints refuse and of its gate under python -O: test_engine_hex_v3.py |
| 3F9A93150C7E1F68 | 2026-12-25 07:50 | src/toolkit | the gloo premise is asked of the installed torch instead of assumed: test_gino_training_hex_v3.py |
| 989606E568555BA9 | 2026-12-25 12:55 | src/toolkit | --explain: stagnation after fifty checks, one scale for both residual checks, zero iterations at x0, an underflow only the true residual sees: test_hex_fv_solver_hex_v3.py |
| 186CE0A29D5701D9 | 2026-12-25 12:47 | src/toolkit | --explain: a state that changed after the check is refused for its dtype: test_ntk_trajectory_hex_v3.py |
| 89725813017B84BD | 2026-12-25 12:30 | src/toolkit | files outside the toolkit, refused paths, --explain (values and arguments compared part by part, order, state left behind, control run): test_operator_mutants.py |
| 3009955CB03FFB39 | 2026-12-25 10:47 | src/toolkit | --explain: the default seed of the difference check: test_param_ntk_hex_v3.py |
| A9102D32A552FAB6 | 2026-12-25 10:33 | src/toolkit | survivors of operator_mutants: each refusal by its own reason, provenance against a second computation, limits, git state; all classes run when the file is started directly: test_phase1_protocol_hex_v3.py |
| 028A5D5CFD01AD3C | 2026-12-25 10:47 | src/toolkit | --explain: both ends of the allowed range of default_flips_total: test_preapproval_pr91_contract_v2.py |
| D8D8B03ABEBA3326 | 2026-12-25 10:52 | src/toolkit | --explain: _i1_level_holds answers True or False, never None: test_reference_case_hex_v3.py |
| 452E52DF6624D225 | 2026-12-25 07:55 | src/toolkit | every built-in optimizer trains or is refused at construction, sparse gradients name the parameter: test_runner_hex_v3.py |
| 418734677E9C88B3 | 2026-12-25 07:58 | src/toolkit | survivors of operator_mutants in verify_sources: test_verify_sources_gate.py |
| C806281C4528454B | 2026-12-25 15:03 | src/toolkit | the recorded engine mirror state (AGENTS.md, ROADMAP) follows the engine: test_hex_timestep_contract.py |
| C7274158FDA70217 | 2026-12-26 01:47 | src/toolkit | JSON checkpoints: what is not finite, given twice, split or no object is refused and files stay, the rest comes back to the bit: test_engine_hex_v3.py |
| 72B9221B605FA850 | 2026-12-26 01:41 | scripts | 723 mutants (+8, one adapted): JSON checkpoints of the engine: mutation_probe.py |
| 2988FDBD89A2BF57 | 2026-12-26 10:23 | scripts | 742 mutants (+27 to main, three adapted): integers, counters, metric names, long file names and UTF-8 of the JSON checkpoints: mutation_probe.py |
| 66B068032C2A6AE2 | 2026-12-26 10:22 | src/toolkit | JSON checkpoints: integers beyond 640 digits, counters that are none and metric names that are no file name are refused on every rank: test_engine_hex_v3.py |
| EE7C02B54B20E363 | 2026-12-26 10:21 | src/toolkit | without fork nothing records executed lines, and 3 s are too short for a new interpreter per mutant: test_operator_mutants.py |
| C9E27D0D5D77A929 | 2026-12-26 10:38 | src/toolkit | JSON checkpoints: three tests of accepted values fail by an assertion, not by the error of the engine: test_engine_hex_v3.py |
| 910FD5F144FE3C99 | 2026-12-28 08:25 | src/toolkit | the expected ruff pin is read from requirements-dev.txt instead of a fixed version, so a version bump needs no edit here: test_ci_parity.py |
| FF71EC073A7EF295 | 2026-12-28 08:53 | src/toolkit | JSON checkpoints: two metric names of one file and more than 200 levels are refused on every rank: test_engine_hex_v3.py |
| 460D92BA49074650 | 2026-12-28 08:59 | src/toolkit | T1: no dataset on a lattice whose nodes do not tell the modes apart: heat_operator_task_hex_v3.py |
| 1F0DCAA20DD380BF | 2026-12-28 09:12 | src/toolkit | T1 aliasing: accepted exactly where the sampled basis has full rank: test_heat_operator_task_hex_v3.py |
| 96BEBAC1E9543801 | 2026-12-28 09:01 | spec | in-repo derived, 2026-12-28: aliasing rule, node order, reference of the relative errors: HEAT_OPERATOR_TASK_v1.md |
| 7CE847E62FCA93C3 | 2026-12-28 09:13 | scripts | 761 mutants (+19, three adapted): metric names of one file, nesting depth, aliased T1 modes: mutation_probe.py |
| 4D022B992A411B7C | 2026-12-28 09:27 | src/toolkit | JSON checkpoints: accepted names and depths fail by an assertion: test_engine_hex_v3.py |
| 78DF11F9E0CA324F | 2026-12-28 09:26 | src/toolkit | T1 aliasing on the torus as one integer condition, 3 p^2 + 4 q^2 < N^2: heat_operator_task_hex_v3.py |
| 3C0199B2F5055A5B | 2026-12-28 09:27 | src/toolkit | T1 aliasing: cutoffs at the boundary of the torus condition: test_heat_operator_task_hex_v3.py |
| D4189292BE911547 | 2026-12-28 09:26 | spec | in-repo derived, 2026-12-28: torus condition without redundant parts: HEAT_OPERATOR_TASK_v1.md |
| 94F60E9EC2A7CFEC | 2026-12-28 09:27 | scripts | 759 mutants (+17, three adapted): the torus condition of T1 is one comparison: mutation_probe.py |
| D5C3784601EAE165 | 2026-12-28 10:51 | src/toolkit | JSON checkpoints: the depth test raises the recursion limit to 8000, not 20000: test_engine_hex_v3.py |
| A4ED938C0086290F | 2026-12-28 17:34 | src/toolkit | explicit Euler refuses an overflowing L_c u instead of returning NaN: hex_fv_solver_hex_v3.py |
| 5E601B00DA0F7770 | 2026-12-28 17:34 | spec | in-repo derived, 2026-12-28: explicit Euler never returns inf or NaN: HEX_FV_SOLVER_v1.md |
| 52BF5411203E43A4 | 2026-12-28 17:42 | src/toolkit | edge cases of the time steppers: step count, shape, finiteness, magnitude: test_hex_fv_solver_hex_v3.py |
| 37DC4DEE692CA4F9 | 2026-12-28 17:42 | src/toolkit | edge cases of the T1 metrics: broadcasting, NaN and inf, one zero truth, H1 range: test_heat_operator_task_hex_v3.py |
| 34E99A9E6F1CF350 | 2026-12-28 17:34 | src/toolkit | Crank-Nicolson response: step counts -1 and 1.5: test_spectral_audit_hex_v3.py |
| 42205C79FD235D31 | 2026-12-29 11:14 | src/toolkit | H1 seminorm as a scaled edge sum: heat_operator_task_hex_v3.py |
| 5CBBD323AE33BC87 | 2026-12-29 11:14 | src/toolkit | comments follow the scaled H1 metric: phase1_protocol_hex_v3.py |
| 432EC0A6C2C11435 | 2026-12-29 11:14 | src/toolkit | H1 against exact arithmetic, constants, scales, forged lattice: test_heat_operator_task_hex_v3.py |
| D7C65937EDCCF36E | 2026-12-29 11:14 | src/toolkit | the former H1 overflow is an ordinary swap: test_phase1_protocol_hex_v3.py |
| 4057E863A60DF97F | 2026-12-29 11:14 | spec | in-repo derived, 2026-12-29: H1 edge sum, the rule on negative energy dropped: HEAT_OPERATOR_TASK_v1.md |
| 69453B0455544FF0 | 2026-12-29 11:14 | spec | in-repo derived, 2026-12-29: note on the former H1 overflow: PHASE1_PROTOCOL_v1.md |
| E8D31C6E3CF76764 | 2026-12-29 11:14 | scripts | 8 H1 mutants added, 2 obsolete ones removed: mutation_probe.py |
| 46D57B74CBAC4651 | 2026-12-29 11:14 | scripts/oracles | H1 rounding before and after, against exact arithmetic: h1_seminorm_rounding_oracle.py |
| 041372C7F691732B | 2026-12-29 11:14 | scripts/oracles | replay of the #36/#37 differential and mutation claims from git history: issue36_37_replay_oracle.py |
| 61227A939490B5AC | 2026-12-29 11:47 | src/toolkit | close_process_group: no GIL deadlock at the end of a gloo group: ddp_hex_v3.py |
| 5328924864DFD6B0 | 2026-12-29 11:47 | src/toolkit | TestCloseProcessGroup; the tests end their groups with it: test_ddp_hex_v3.py |
| 6E03757A4C578C7E | 2026-12-29 11:47 | src/toolkit | the tests end their groups with close_process_group: test_gino_training_hex_v3.py |
| A01089DB700CD121 | 2026-12-29 11:47 | src/toolkit | a hanging baseline run of the mutation probe is stopped and red: test_hex_timestep_contract.py |
| 968BC455259A2378 | 2026-12-29 11:47 | src/toolkit | every CI job has a time limit: test_ci_parity.py |
| 8329E49490DAB078 | 2026-12-29 11:47 | spec | in-repo derived, 2026-12-29: v1.13, section 9, ending the process group: DDP_RUNNER_v1.md |
| 1CFFB41D227137D6 | 2026-12-29 11:47 | spec | in-repo derived, 2026-12-29: a truth constant up to rounding: HEAT_OPERATOR_TASK_v1.md |
| DE86309708B2CDBF | 2026-12-29 11:47 | scripts | time limit for baseline runs, 4 mutants, lines shown at once: mutation_probe.py |
| EBE8A9E0F16A467A | 2026-12-29 11:47 | scripts/oracles | hang or no hang at the end of a gloo group: gloo_teardown_gil_oracle.py |
| C761F0521AEFDF26 | 2026-12-29 11:47 | scripts/oracles | ends its group with close_process_group: dcp_2rank_gloo_oracle.py |
| 696B7A365EA51C7F | 2026-12-29 11:47 | scripts/oracles | ends its groups with close_process_group: dcp_worldsize_change_oracle.py |
| BEE59BB2F0F720A7 | 2026-12-29 11:47 | scripts/oracles | ends its group with close_process_group: dcp_bundle_2rank_oracle.py |
| CE177F3EAAC90DB0 | 2026-12-29 11:47 | scripts/oracles | ends its group with close_process_group: gino_ddp_gloo_oracle.py |
| B66400382ED84EAE | 2026-12-29 11:47 | scripts/oracles | ends its group with close_process_group: gino_ddp_realview_oracle.py |
| 3E08A593B71B10FA | 2026-12-29 14:08 | src/toolkit | in-repo derived, 2026-12-29: no-flux heat layer on the hex triangle: hex_neumann_hex_v3.py |
| 57135A8553A44081 | 2026-12-29 14:08 | src/toolkit | in-repo derived, 2026-12-29: contract tests of the no-flux layer: test_hex_neumann_hex_v3.py |
| 634E79BF363A62A3 | 2026-12-29 14:08 | src/toolkit | every T1 metric checks its lattice: heat_operator_task_hex_v3.py |
| BE0F9CDDA8CE2BBB | 2026-12-29 14:08 | src/toolkit | every T1 metric checks its lattice: test_heat_operator_task_hex_v3.py |
| 9DA28FE67F4E6E27 | 2026-12-29 14:08 | spec | in-repo derived, 2026-12-29: no-flux layer, and what a boundary shift can measure: HEX_NEUMANN_v1.md |
| 16E703D3719CCD07 | 2026-12-29 14:08 | spec | in-repo derived, 2026-12-29: lattice rule of the metrics: HEAT_OPERATOR_TASK_v1.md |
| 55E2B0606CD87AF7 | 2026-12-29 14:08 | scripts | 19 mutants of the no-flux layer, 1 adapted: mutation_probe.py |
| ED1FE99A1519E888 | 2026-12-29 14:08 | scripts | the no-flux tests under every OpenBLAS kernel, as in ci.yml: ci_local.py |
| 18306F3BB5849753 | 2026-12-29 14:08 | scripts/oracles | verification of the no-flux layer and the boundary-shift bound: neumann_boundary_shift_oracle.py |
| 633A438DFF18900D | 2026-12-29 17:00 | scripts/oracles | bound for the means of a test set, the registered torus axis: neumann_boundary_shift_oracle.py |
| F46DA0A91B48A58D | 2026-12-29 17:00 | scripts | 4 mutants of the boundary-shift bound: mutation_probe.py |
| 6CE25DFAD8B20675 | 2026-12-29 17:00 | src/toolkit | tests of the boundary-shift bound: test_hex_neumann_hex_v3.py |
| 85894BB022403115 | 2026-12-29 17:00 | src/toolkit | the boundary condition is no input of the model: test_gino_adapter_hex_v3.py |
| 970A33C0C21FA0BE | 2026-12-29 17:00 | spec | in-repo derived, 2026-12-29: corrected bound, section 6.3 on the torus axis: HEX_NEUMANN_v1.md |
| CDB0796A46C3AD9E | 2026-12-29 17:00 | spec | in-repo derived, 2026-12-29: torus axis named as in D6: HEAT_OPERATOR_TASK_v1.md |
| C58B03A841F2A1A4 | 2026-12-29 17:13 | spec | in-repo derived, 2026-12-29: torus reference values, owner decision, still DRAFT: PREREGISTRATION_PHASE1_v1.md |
| 6579240F5E9631F2 | 2026-12-29 17:13 | spec | in-repo derived, 2026-12-29: owner decision on section 6.4: HEX_NEUMANN_v1.md |
| B7817AE726AFACED | 2026-12-29 17:13 | src/toolkit | binds the torus reference values and the cited line numbers: test_preregistration_candidate_hex_v3.py |
| A7E2FEA148A325DD | 2026-12-29 22:58 | spec | in-repo derived, owner decisions of 2026-12-29 (eleven), still DRAFT: PREREGISTRATION_PHASE1_v1.md |
| E28CE05C2457062B | 2026-12-29 22:58 | spec | in-repo derived, owner decisions of 2026-12-29: clamp, 50 timed inputs: PHASE1_PROTOCOL_v1.md |
| 7D025B1659028B6B | 2026-12-29 22:58 | spec | in-repo derived, owner decisions of 2026-12-29: questions 1-6: GINO_TRAINING_PHASE1_v1.md |
| 03E5B66326EABD1F | 2026-12-29 22:58 | spec | in-repo derived, owner decisions of 2026-12-29: not used in Phase 1 v1: ABSTAIN_GATE_v1.md |
| 5AAA14F6C251350A | 2026-12-29 22:58 | src/toolkit | owner decisions of 2026-12-29: clamped interpolation, 50 timed inputs: phase1_protocol_hex_v3.py |
| F0CBB4F0B70FA687 | 2026-12-29 22:58 | src/toolkit | tests of the clamp and the timed inputs: test_phase1_protocol_hex_v3.py |
| AFAEF621548F83BB | 2026-12-29 22:58 | src/toolkit | owner decisions of 2026-12-29: recipe docstring only: gino_training_hex_v3.py |
| ED4C79298CB7ADD7 | 2026-12-29 22:58 | src/toolkit | binds the eleven decisions to code and evidence: test_preregistration_candidate_hex_v3.py |
| DAE6020570CB8A8F | 2026-12-29 22:58 | scripts | 8 mutants for the owner decisions of 2026-12-29: mutation_probe.py |
| 6277C135A72F002D | 2026-12-29 23:07 | spec | in-repo derived, owner decisions of 2026-12-29: two sentences of section 8 made exact: PREREGISTRATION_PHASE1_v1.md |
| 4645010F70A9B101 | 2026-12-29 23:30 | spec | in-repo derived, owner addendum of 2026-12-29: GINO latency on the same 50 inputs, still DRAFT: PREREGISTRATION_PHASE1_v1.md |
| D0B488380D6A84E9 | 2026-12-29 23:30 | spec | in-repo derived, owner addendum of 2026-12-29: latency shape (50, 10), config_digest: PHASE1_PROTOCOL_v1.md |
| 1D9F7230BD5A4CD9 | 2026-12-29 23:30 | spec | in-repo derived, phase1_config_digest: GINO_TRAINING_PHASE1_v1.md |
| B1FA2B2CB3ED012F | 2026-12-29 23:30 | src/toolkit | owner addendum of 2026-12-29: latency shape (50, 10): phase1_protocol_hex_v3.py |
| 5FF82343DF2F48D0 | 2026-12-29 23:30 | src/toolkit | tests of the latency layout: test_phase1_protocol_hex_v3.py |
| 3B8F171FB9EB4C81 | 2026-12-29 23:30 | src/toolkit | phase1_config_digest: one digest for all seeds of a run: gino_training_hex_v3.py |
| E25D06AEEBA90D32 | 2026-12-29 23:30 | src/toolkit | tests of phase1_config_digest: test_gino_training_hex_v3.py |
| 8439BE8F35023A6B | 2026-12-29 23:30 | src/toolkit | binds the addendum's latency layout: test_preregistration_candidate_hex_v3.py |
| F6DBB473AF999600 | 2026-12-29 23:30 | scripts | 6 mutants for the latency layout and the config digest: mutation_probe.py |
| 3BE2A37C253E0546 | 2026-12-30 14:02 | src/toolkit | in-repo derived, runs Phase 1 end to end (spec/PHASE1_RUN_v1.md): phase1_run_hex_v3.py |
| E874D176676D458A | 2026-12-30 14:02 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| 87B1C2384F558DB4 | 2026-12-30 13:52 | src/toolkit | the grade of a decision follows the status line of the preregistration: phase1_protocol_hex_v3.py |
| 76AB13B849028F30 | 2026-12-30 14:02 | src/toolkit | tests of the grade and of the status line: test_phase1_protocol_hex_v3.py |
| 3FEBDABDAD28A428 | 2026-12-30 14:03 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| CA32FA41B1E3B656 | 2026-12-30 14:03 | spec | in-repo derived, 2026-12-30: grade and preregistration_status: PHASE1_PROTOCOL_v1.md |
| 42B97F2828FB8562 | 2026-12-30 13:55 | scripts | in-repo derived, command line of the Phase 1 program: run_phase1.py |
| A5B0B066CFD5CB03 | 2026-12-30 14:03 | scripts | 19 mutants for the Phase 1 program and the grade: mutation_probe.py |
| 709716F2291961EA | 2026-12-30 15:11 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| 4C33D5BED52E2CF0 | 2026-12-30 15:17 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| 6EEB2D8C2573FDAE | 2026-12-30 17:03 | src/toolkit | in-repo derived, runs Phase 1 end to end (spec/PHASE1_RUN_v1.md): phase1_run_hex_v3.py |
| 01E8737BCC4FF087 | 2026-12-30 17:04 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| 47508A7DBA2BDE77 | 2026-12-30 17:03 | src/toolkit | ood_loss; the grade of a decision follows the status line of the preregistration: phase1_protocol_hex_v3.py |
| 3253D3A4EFA5F6BD | 2026-12-30 17:03 | src/toolkit | tests of the grade and of the status line: test_phase1_protocol_hex_v3.py |
| 8CF2E526080FF684 | 2026-12-30 17:11 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| D2995547ECEF3EDA | 2026-12-30 17:11 | spec | in-repo derived, 2026-12-30: grade and preregistration_status: PHASE1_PROTOCOL_v1.md |
| BDC1F840291F319C | 2026-12-30 17:03 | scripts | in-repo derived, command line of the Phase 1 program: run_phase1.py |
| 0DE6586B65F99CAF | 2026-12-30 17:10 | scripts | 29 mutants for the Phase 1 program, the grade and ood_loss: mutation_probe.py |
| A9718588A7A8EF7C | 2026-12-30 17:11 | src/toolkit | the negative control names its step exactly: test_ci_parity.py |
| 924F648F9C00E0A0 | 2026-12-30 17:08 | scripts | commands of phase1-windows.yml: ci_local.py |
| 2137739065C2166D | 2026-12-30 17:37 | scripts/oracles | in-repo derived, which GINO operation repeats bit for bit: gino_repeatability_oracle.py |
| AB6C567A5924FAA5 | 2026-12-30 17:37 | scripts | commands of phase1-windows.yml: ci_local.py |
| EC3AB7C8DD21DF5C | 2026-12-30 17:49 | scripts/oracles | in-repo derived, which GINO operation repeats bit for bit: gino_repeatability_oracle.py |
| 832BD5E78EFE2566 | 2026-12-30 17:48 | src/toolkit | in-repo derived, runs Phase 1 end to end (spec/PHASE1_RUN_v1.md): phase1_run_hex_v3.py |
| D5C0A5C3C86A0C4C | 2026-12-30 17:48 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| 8833978710F520AA | 2026-12-30 17:48 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| BEE53832BB85F866 | 2026-12-30 17:48 | scripts | 30 mutants for the Phase 1 program, the grade and ood_loss: mutation_probe.py |
| 54AF0E4CE5551237 | 2026-12-30 18:52 | src/toolkit | in-repo derived, checks a Phase 1 run directory from its files: phase1_verify_hex_v3.py |
| 81841C0BF0E5DD4B | 2026-12-30 18:49 | src/toolkit | a second try when Windows reports a file held by another program: checkpoint_integration_hex_v3.py |
| 2500C715A205FF0A | 2026-12-30 18:51 | scripts/oracles | in-repo derived, the error GINO has to beat and the coverage of the registered bound: phase1_design_oracle.py |
| D6E1FAFE2350DCAF | 2026-12-30 18:51 | src/toolkit | in-repo derived, runs Phase 1 end to end (spec/PHASE1_RUN_v1.md): phase1_run_hex_v3.py |
| 73E319E09E380B7A | 2026-12-30 18:56 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| CC8F316306D32055 | 2026-12-30 18:47 | src/toolkit | ood_loss, seed_t_upper; the grade of a decision follows the status line of the preregistration: phase1_protocol_hex_v3.py |
| 484CE3D257AAE882 | 2026-12-30 18:51 | src/toolkit | tests of the grade and of the status line: test_phase1_protocol_hex_v3.py |
| FC15334FBAB64C43 | 2026-12-30 19:05 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| 4A434508F1A084C4 | 2026-12-30 19:01 | spec | in-repo derived, 2026-12-30: grade and preregistration_status: PHASE1_PROTOCOL_v1.md |
| 3A6AC6D1ED0B1153 | 2026-12-30 18:53 | scripts | in-repo derived, command line of the Phase 1 program: run_phase1.py |
| 388EF491D03C08A2 | 2026-12-30 19:05 | scripts | 48 mutants for the Phase 1 program, the grade and ood_loss: mutation_probe.py |
| D9298392FF0CA247 | 2026-12-30 19:10 | scripts/oracles | in-repo derived, the error GINO has to beat and the coverage of the registered bound: phase1_design_oracle.py |
| D61E3F73D3A6AB20 | 2026-12-30 19:10 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| 8910406FE5293F23 | 2026-12-30 23:32 | src/toolkit | an approval has one exact form (is_approved); ood_loss, seed_t_upper: phase1_protocol_hex_v3.py |
| B93F89538A5DBB4D | 2026-12-30 23:32 | src/toolkit | in-repo derived, runs Phase 1 end to end (spec/PHASE1_RUN_v1.md): phase1_run_hex_v3.py |
| 5414EF16AB68E726 | 2026-12-30 23:32 | src/toolkit | in-repo derived, checks a Phase 1 run directory from its files: phase1_verify_hex_v3.py |
| 70B78CE183D718A1 | 2026-12-30 23:36 | src/toolkit | tests of the grade and of the status line: test_phase1_protocol_hex_v3.py |
| DF3C52EC411DA1D3 | 2026-12-30 23:38 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| 1275325F338E154B | 2026-12-30 23:53 | spec | in-repo derived, 2026-12-30: contract of the Phase 1 program: PHASE1_RUN_v1.md |
| 81C494377C0655BB | 2026-12-30 23:39 | spec | in-repo derived, 2026-12-30: grade and preregistration_status: PHASE1_PROTOCOL_v1.md |
| EA5D3D958803BFA0 | 2026-12-30 23:36 | scripts | 60 mutants for the Phase 1 program, the approval and ood_loss: mutation_probe.py |
| 4F253B610A12F6C9 | 2026-12-31 00:14 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| FA231BC0C64240A6 | 2026-12-31 00:16 | src/toolkit | tests of the Phase 1 program, synthetic tensors only: test_gino_phase1_run_hex_v3.py |
| 6994858C0FE5E372 | 2026-12-30 23:24 | src/toolkit | an assertion without a pattern where no refusal is expected: test_gino_phase1_run_hex_v3.py |
| 348D47FFEBFBFF3B | 2026-12-31 17:30 | spec | amendment 2026-12-31, coverage and an H0 without a comparison: PHASE1_PROTOCOL_v1.md |
| 27CCF0E783B92000 | 2026-12-31 17:30 | spec | section 7d, coverage per test set in the report: PHASE1_RUN_v1.md |
| 04C7792CAA30C42F | 2026-12-31 17:42 | src/toolkit | the report tells not evaluable from no advantage measured: phase1_run_hex_v3.py |
| 40F502513B4E496E | 2026-12-31 17:42 | src/toolkit | tests of the coverage in the report, synthetic numbers only: test_gino_phase1_run_hex_v3.py |
| 49A2FA3BCA2F1783 | 2026-12-31 17:51 | src/toolkit | tests of the coverage in the report, synthetic numbers only: test_gino_phase1_run_hex_v3.py |
| 0F7FDCAA8EA64D33 | 2026-12-31 19:30 | spec | a not evaluable H0 can hide a disadvantage: PHASE1_PROTOCOL_v1.md |
| 437981E220E4CDD1 | 2026-12-31 19:30 | spec | section 7d, the same wording in the table: PHASE1_RUN_v1.md |
