# Independent project structure and runtime review

**PASS — maximum finding score2/10; threshold3.** Stage1 `docs/practical_paper_review_round2.json` is PASS0 and all its reviewed file hashes still match. No new clinical fitting or evaluation was performed.

The review follows the real CLI → review gate → source base/head fit → anchor adapters → exact selection lock → frozen prediction evaluation → paired statistical report → combined human report path. The separate practical package preserves the signed historical experiment implementation.

## Findings

| ID | Score | Location | Finding |
| --- | --- | --- | --- |
| S1 | 2 | medicalprohrust/practical/runner.py:36-44; medicalprohrust/practical/summary.py:570-623; scripts/report_all_experiments.py:1-11 | The automatic select/lock/evaluate/report code hash set covers practical data, onboarding, runner, statistics and selection CLI, plus the separate data fingerprint covers config and inputs. The final human renderer and its CLI are not in that automatic set and read derived CSVs without revalidating report_protocol.json. This does not change selected models or inferential statistics. Their exact current hashes are included in this review; the required completion audit must verify them and the rendered source manifest against the actual locked outputs before delivery. |

No finding exceeds the acceptance threshold; no implementation or statistical remediation is required before execution. The final human renderer is part of this reviewed snapshot and must remain matched through the planned completion audit.

## Verified contracts

### CLI and authorization gate

select and lock verify both review scores and exact required runtime/config digests before model fitting; evaluate and report require the resulting lock. Independent direct production-gate checks accepted matching hashes and rejected score4/statistics mutation.

Locations: `scripts/run_practical_experiments.py:13-31`, `medicalprohrust/practical/runner.py:75-86`, `medicalprohrust/practical/runner.py:357-361`.

### Native old package boundary

build_practical_data reuses original verified extraction and original lock validator. All17 signed old code/config files currently match original lock. No legacy modules or signed artifacts were edited in this review.

Locations: `medicalprohrust/practical/data.py:154-162`, `medicalprohrust/experiments/runner.py:575-590`.

### Patient/data contract

Exact patient/study ISUP join preserves original ge2 labels. Diagnosis-independent source600/anchor285 split and nested5/10/20/50 draws preserve val295/test296 and shared anchor IDs/assignments. Model features are patient-pooled feature coordinates; identifiers, centers and grades remain outside predictive inputs.

Locations: `medicalprohrust/practical/data.py:24-84`, `medicalprohrust/practical/data.py:107-126`, `medicalprohrust/practical/data.py:154-213`.

### Source-only frozen head

Source-only old-view base and three existing heads are saved once, hashed and reused by native FULL/LIFT/RIDGE/pairwise adapters. Anchors fit new scaler/map only. Packet restoration clones a frozen base; H2 applies existing heads after a single fit. Reduced-head variants have separate bases and explicit reference dimensions.

Locations: `medicalprohrust/practical/runner.py:227-264`, `medicalprohrust/practical/runner.py:405-450`, `medicalprohrust/practical/runner.py:842-874`.

### Budgets and H3 roles

H3 roles use source/validation probes only; native384 weak head is shared by replacement/addition. Larger refit and weighted-ensemble budgets are disclosed. H2 primary n5 complete15/n10 mixed20 input-bag conditions and diffusion-derived ADC caveat agree with protocol. Direct supervised heads use n extra anchor diagnoses with fold-local CV and explicit Laplace fallback, without retries.

Locations: `medicalprohrust/practical/runner.py:514-665`, `medicalprohrust/practical/runner.py:853-860`, `medicalprohrust/practical/runner.py:1271-1279`, `configs/practical_experiments.json`, `docs/practical_experiments_protocol.md`.

### Resume, paths and lock

Output root confinement rejects old experiment directory. Source bases and selected artifacts validate fingerprint/spec and payload hashes on resume. Lock requires exact1984 IDs, no duplicates, hashes selected payloads and all relevant stored base/receipt JSON/joblib artifacts; evaluation validates lock before and after writing predictions.

Locations: `medicalprohrust/practical/runner.py:47-64`, `medicalprohrust/practical/runner.py:227-264`, `medicalprohrust/practical/runner.py:330-354`, `medicalprohrust/practical/runner.py:673-754`.

### Expected matrix

Independent production expected_record_ids call with registered config gave1984 records and240 pairwise records, all complete_two_old. Pairwise methods share native384 bases and use old0 only. No mixed pairwise rows are registered.

Locations: `medicalprohrust/practical/runner.py:267-298`, `medicalprohrust/practical/runner.py:735-754`.

### Paired inference

Metrics are computed per fitted anchor replicate then averaged. Shared center x ISUP patient bootstrap blocks and shared anchor-repeat weights preserve comparisons across methods/heads; patient swap blocks are shared across every repeat/head. Production report requires primary families6/6/2 and exact repeat IDs; Holm is within predeclared family. Noninferiority is explicitly descriptive/unadjusted.

Locations: `medicalprohrust/practical/statistics.py:10-106`, `medicalprohrust/practical/runner.py:1171-1464`, `medicalprohrust/experiments/metrics.py:66-103`.

### Final report contract

Historical rendering executed read-only and returned24 experiment sections. New renderer requires all H1/H2/H3 metrics, macro H2 curves,18 primary per-head H2 rows and paired effect families; each experiment has two-sentence description, metric table and scoped effect text. Actual new results and final file do not yet exist and must be audited after execution.

Locations: `medicalprohrust/practical/summary.py:126-623`.

## Verification and practical limits

The targeted synthetic suite passed46 tests in7.84s; Ruff passed. The end-to-end test uses the actual production selection, lock, evaluation, report and resume functions with a small synthetic cohort; it patches review authorization and the data-protocol output destination for test isolation, not estimator fitting or evaluation. Separate direct checks exercised the real review gate, score/hash rejection, output boundary, full registered1984-record matrix,240 complete-only pairwise records and all17 historical signed code/config hashes. Native384 tests use a fitted LR head and check exact unchanged coefficients/intercepts/source probabilities through adapter packet roundtrips.

A read-only call to the historical renderer successfully constructed24 experiment sections. No clinical campaign or final all-experiments report was generated. No source implementation files were edited. The full exact hash snapshot is in the companion JSON, covering all practical modules, both CLI scripts, tests, protocol/mapping, historical runtime/config, dependency declarations and the stage1 review.

## Remaining execution and delivery checks

Create the combined matching review gate; then run clinical select, lock, evaluate and report. Preserve frozen model/statistics/config code and old signed artifacts. After actual execution, independently audit1984 selected records, primary families6/6/2, patient order, paired tables and final human report against its source manifest and the renderer hashes recorded here.
