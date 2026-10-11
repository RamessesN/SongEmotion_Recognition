# E review of A data indexing and split audit

**Reviewer:** Yiheng Wang (E)  
**Reviewee:** Guandu (A)  
**Dates:** Initial reproduction 2026-10-10; submission-base checks refreshed 2026-10-11  
**Status:** Core correspondence and split checks passed; reporting clarifications await A's response.

I ran A's `scripts/index_data.py` into a separate temporary directory and executed eight original function definitions from `notebooks/split_audit.ipynb`, covering source loading, ID auditing, manifest construction, split auditing, artist overlap and distribution tests. Notebook demo creation and top-level writes were excluded. A's source files and delivered outputs were preserved. Reproduction entry point: `python scripts/review_a.py`.

## Reproduced checks

| Check | Result |
|---|---|
| Index script exit code | 0 |
| Audio, metadata, labels and split correspondence | 3,554 rows; zero source-ID anomalies |
| Existing versus reconstructed manifest | Song ID, path, label and split match |
| Existing versus reconstructed labels and splits | Match |
| Official split Song ID intersections | Zero for all three split pairs |
| Official source labels and splits versus manifest | Match |
| Audio paths present | All 3,554 |
| Split counts | Train 2,490; validation 532; test 532 |
| Total class counts | Q1 875; Q2 915; Q3 808; Q4 956 |
| Shared artists | Train/validation 230; train/test 217; validation/test 119 |
| Class-distribution chi-square | chi2=0.524; p=0.9975; dof=6 |
| Genre-distribution chi-square | chi2=724.275; dof=62 |

Evidence is saved in `review_results.json`, `reproduced_class_counts.csv`, `reproduced_artist_overlap.csv` and `index_reproduction.log`. The JSON records the source hashes of A's index script and notebook.

## Reporting findings

1. **README dataset version is corrected on current main.** The original development snapshot described Balanced, with 3,232 songs and 2,264/484/484 splits. Submission base `5a44f8825fe8112695b707f9ea78eb3b8639f2f4` correctly describes Complete, with 3,554 and 2,490/532/532. This item is resolved.
2. **Genre p=0.0 is rounding, not a zero probability.** The unrounded result is approximately `1.2752e-113`; scientific notation would be clearer. Class-distribution and genre-distribution tests have different outcomes, so they should not be summarised as all distributions being consistent. Also, 24 of 96 expected cells are below 5 and exploding multi-label genres counts a song more than once, weakening the independence assumption. The statistic should have an explicit qualification; issue #3's requested effect-size or per-song follow-up remains for A.
3. **The Top 12 genre chart uses a selected-tag denominator.** Each split's denominator is the sum of its selected Top 12 genre counts, not its song count. A song can contribute multiple tags. Clarify the axis or caption so readers do not interpret it as the percentage of songs with a genre.
4. **Disjoint Song IDs do not establish unique recordings.** The ID audit passes while C's reviewed duplicate recordings can still cross splits. Retain this limitation and the team's issue #2 decision in the evaluation discussion. E did not independently repeat C's listening checks.

The small-cell and multi-label qualifications are limits on the current genre chi-square calculation; they do not invalidate the reproduced ID and official-split correspondence checks.

## Remaining review actions

- [ ] Guandu responds to the reporting findings and records which changes were accepted.
- [ ] Guandu completes the outstanding genre interpretation and audit-report details in issue #3.
- [ ] Liangkun independently reviews E's configuration, training statistics and PCA fit scope.

Author responses and independent sign-off remain pending. This review does not claim that issue #3 is closed or that another member's review has occurred.

