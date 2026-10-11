# E submission history and team handover

**Owner:** Yiheng Wang (E)  
**Updated:** 2026-10-11

E delivers R1 evaluation design, R2 log-Mel generation and PCA exploration, and the required review of A. The [delivery guide](E-work-guide.md) maps requirements to evidence and provides reproduction commands.

## Development and submission baseline

Development used the downloaded main snapshot `f6f9d8d1fc5212182048523c62bffb707cd3a411`. Its ZIP SHA256 is `135b3f89f1dadbdbb984d37a684afbe9b40ecde4a888c3cd0ed4da2b0b194fcf`.

The [E branch](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/tree/feature/e-logmel-pca-r1r2) was created from main `5a44f8825fe8112695b707f9ea78eb3b8639f2f4`, including B's integrated work. E's loader, audio configuration, manifest, 75-feature table and A audit dependencies are unchanged between these bases. The newer README correctly describes Complete and its split counts.

The initial delivery is [commit a08c782c](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/commit/a08c782c1964af3ebd4bf212a074166a15d6a3c1), containing 52 E-only files. A server-archive comparison verified every submitted file and confirmed that A/B/C/D baseline files were unchanged. Submission used GitLab's Commits API because this server disabled Git-over-HTTP and SSH was timing out. The branch retains genuine main ancestry.

The [English documentation commit aea12f41](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/commit/aea12f414972800d5913ff89b9965413c718bf6a) adds the D-to-E interface check and translates E's guide, evaluation protocol, submission notes and review record. The original 2026-10-10 offline ZIP and patch remain historical copies, rather than the current English delivery.

## Acceptance evidence

| Check | Result and evidence |
|---|---|
| E unit tests | Eight passed; `reports/e_delivery/unit_tests.log` |
| Saved PCA and on-demand inputs | Passed; `check_verification.json` |
| Full log-Mel generation and held-out input checks | 2,490 train and 1,064 held-out inputs; `full_verification.json`, `reports/logmel/held_out_input_check.json` |
| A index and split reproduction | Passed; `reports/e_review_a/review_results.json` |
| Compatibility with the current main base | Dependencies unchanged; `submission_base_check.json` |
| D feature-table handover | Identical aligned inputs and ordered columns; `feature_interface_check.json` |

Model score templates are blank. These checks validate data, representations and reproducibility; they are not classifier-performance results.

## Issue handover

| Issue | E's contribution | Remaining owner or action |
|---|---|---|
| [#8 feature-table interface](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/8) | Verified D's interface and E's identical PCA inputs | D coordinates any remaining consumer confirmations |
| [#6 R1 status](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/6) | Published evaluation protocol on E's feature branch | Whole-team alignment date, attendees and approval |
| [#2 shared policies](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/2) | E supports `normalize=none`, option (a), and no train+validation final retraining | Guandu and team record the final decision |
| [#3 A audit follow-ups](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/3) | Reproduction evidence and statistical/reporting review | Guandu confirms fixes and unresolved explanations |

On 2026-10-11, E posted and read back these English comments:

- [Issue #8 interface confirmation](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/8#note_28740).
- [Issue #6 evaluation-protocol delivery](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/6#note_28742).
- [Issue #2 E's policy position](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/2#note_28745).
- [Issue #3 E-to-A review findings](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/3#note_28746).

The independent reviewer for E is Liangkun, as specified in the allocation. [Issue #10](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/10) was created and assigned to his verified GitLab account `lc2108`. It contains reproduction commands and an unchecked review checklist for log-Mel parameters, valid-frame statistics, fixed held-out transformations, PCA's train-only fit and interpretation limits. E's own test results do not replace his review.

The issue activity record is `reports/e_delivery/issue_activity.json`. These replies complete E's handover actions; they do not close shared issues or supply the remaining author responses, meeting confirmation or independent review.

Course-staff issues #7 and #9 request that coursework projects do not create Merge Requests. This handover uses branch commits and issue records; any eventual integration into main follows the team's authorised process. Whole-team decisions and another member's review are not marked complete on their behalf.

