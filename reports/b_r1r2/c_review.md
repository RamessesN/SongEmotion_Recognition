# Kaiyuan — review of Yuwei's audio processing / B→C 交叉审核

Local evidence refreshed on 2026-10-10. This is a review draft for GitLab; it has not been posted.

## English review

I checked the current 3,554-row audio quality table against the manifest and the anomaly
and duplicate-review tables. All Song IDs are unique and aligned; labels/splits agree;
the audit records all files present and decoded, with 480,000 output samples each.
The five existing loader tests were rerun successfully under Windows/Python 3.12.5
(see `acceptance_test_log.txt`). The current full audit report records a 266-second run;
the full audio audit was not rerun during this B implementation.

The 531 duration-deviation records and five heavy-clipping records match the audit
threshold results by ID. All 536 actions are recorded as retained and flagged only.
The loader defaults to no per-clip normalisation; D's table also explicitly uses this
policy and excludes trailing padding from time-averaged features.

The four byte-identical pairs have equal file/content hashes within the current audit.
The other four pairs carry Yuwei's dated listening confirmations; I checked their records,
not an independent listening session. Of eight reviewed pairs, two cross train/validation
and two cross validation/test; no reviewed pair crosses train/test. This is a statement
about identified pairs, not proof of an exhaustive duplicate search.

Two reporting clarifications remain:

1. Q1 mean RMS recalculates to -16.34848457142857 dBFS: -16.35 at two decimals or -16.3
   when rounded directly to one. Please reconcile issue #2's -16.4 with the calculation
   method; double rounding is possible but has not been established as the actual cause.
2. [-1,1] is nominal, not a strict bound with normalize=none. The current audit has
   1,763 native peaks and 1,266 output peaks above 1. The design documents no clipping;
   the loader/config comments and issue wording should use the same precise wording.

The earlier saved audit and current run have matching source-file hashes but different
standardised-waveform hashes; a few peak/clipping values differ slightly. Do not claim
byte-identical processed audio across these environments without further investigation.
The current anomaly decisions and reviewed pair memberships remain consistent.

Local acceptance evidence supports the checked items. Yuwei's response and the team's
decision on official cross-split duplicates/normalisation are still needed for review closure.
No changes to manifest, source audio, labels or C's implementation were made in this work.

## 中文对照

已核对当前 3,554 条审计记录，ID、标签、划分和输出长度一致；重新运行五项 loader 测试通过。
266 秒来自已有完整审计报告，本次没有重新跑全量音频审计。

531 条时长异常、5 条高削波记录与阈值结果逐 ID 对应，全部保留并标记。
默认不逐曲归一化，D 的声学统计排除补零区间。四组完全相同文件的配对哈希一致；
另外四组依据 Yuwei 已有试听记录，本次没有独立重听。

仍需说明 Q1 舍入口径和振幅名义范围。旧审计与当前审计的处理波形哈希不同，
不能宣称跨环境逐字节一致；原始文件哈希未变，异常和重复组的主要结论保持一致。
此文件可供 issue #5 审核记录使用，但不能替代 Yuwei 回复或全组决策，也未自动发布。
