# Independent review of statistical inference and sensitivity to individual observations

**Verdict.** The [registered conditional decision](../preregistration.md#main-hypothesis-and-decision) holds on the full story test. Its requirement that every seed show a positive difference is fragile. These results support a claim about the evaluated checkpoints under the specified scoring rule. Generalization to new training seeds remains uncertain.

## How much does one story matter?

For each document and seed, take the reduction in mean token loss from standard residuals to the hybrid under masked diffusion and subtract that reduction under autoregression. Call this difference D, in nats per token. On the full panel, D is +0.0114781 with a paired 95% document interval of [+0.0070003, +0.0160891]. Its point estimate exceeds the [practical reference](../preregistration.md#main-hypothesis-and-decision) of ln(1.01) = 0.0099503. The interval includes smaller gains.

This **post hoc** [deletion analysis](https://www.stata.com/manuals/rjackknife.pdf) omits each document in turn from every matched model. Given n observations with mean m, deleting value x gives (n × m − x)/(n − 1). The table shows the extremes over all 2,048 omissions. Each row uses the same documents. The number of deletions measures sensitivity on this panel. It cannot estimate a probability of replication.

| Training seed | Full D | Lowest D after deletion | Highest D after deletion | Deletions with D ≤ 0 |
|---|---:|---:|---:|---:|
| 17 | +0.0284949 | +0.0281752 | +0.0288459 | 0 |
| 29 | +0.0057461 | +0.0053430 | +0.0063605 | 0 |
| 43 | +0.0001934 | -0.0002569 | +0.0005298 | 31 |
| All | +0.0114781 | +0.0112854 | +0.0117143 | 0 |

For seed 43, 31 individual omissions break the positive sign condition. The mean over seeds stays positive for every omission. We did not recalculate every reduced panel's interval or discard any observations from the registered analysis. The count addresses the sign condition alone.

## How much does one training seed matter?

Dropping seed 17 leaves a positive point estimate with an interval spanning zero. Here each omission removes an entire matched seed. The remaining seeds are averaged within each document, then whole documents are sampled with replacement. These pointwise percentile intervals use 10,000 draws and random seed 2026, following the [registered bootstrap settings](../preregistration.md#main-hypothesis-and-decision). They condition on a different set of trained weights in each row. None is a new registered decision.

| Omitted seed | Remaining mean D | Paired 95% document interval |
|---|---:|---:|
| 17 | +0.0029698 | [-0.0025546, +0.0085676] |
| 29 | +0.0143441 | [+0.0089551, +0.0198395] |
| 43 | +0.0171205 | [+0.0115564, +0.0228482] |

These are overlapping subsets. The [continuation](../amendments.md) also reused the original test panel after initial results were public. Independent replication would require fresh training seeds and a new protected evaluation panel. A small seed sample gives little opportunity to check the normality assumption behind the [seed t tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html).

## Multiple comparisons and selective reporting

**Reporting concern.** The [original explorer export](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/blob/719ea93b9118ecc768a6f0b71933cab57e361b57/src/residual_lab/audit_sensitivity.py#L1114-L1123) labeled a handpicked subset of seed contrasts as robust. That label had no statistical criterion. Expose all unadjusted results and identify the correction family. The field names alone do not establish intentional selection of favorable outcomes.

The [published exploratory seed family](../../results/audit-sensitivity.json) omits AttnRes minus MSAR in each objective. The expanded family below adds those contrasts, covering the full [analysis table](../../results/analysis.json) separately for each complete panel. This expansion is exploratory. The ASCII subset overlaps the full transfer panel. Neither adjustment here includes it or the other exploratory subgroups.

| Panel | Seed test family | Tests | Unadjusted p < 0.05 | Min BH p | BH rejections | Min Holm p | Holm rejections |
|---|---|---:|---:|---:|---:|---:|---:|
| test | published | 21 | 11 | 0.050954 | 0 | 0.089429 | 0 |
| test | expanded | 24 | 12 | 0.050954 | 0 | 0.102205 | 0 |
| transfer | published | 21 | 2 | 0.268717 | 0 | 0.445066 | 0 |
| transfer | expanded | 24 | 3 | 0.259366 | 0 | 0.508647 | 0 |

The threshold is 0.05. [Benjamini–Hochberg (BH)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html) controls the false discovery rate under independence or specified positive dependence. Shared baselines and signed interactions make that assumption uncertain. [Holm](https://www.jstor.org/stable/4615733) controls the familywise error rate given valid individual p-values under arbitrary dependence. Unadjusted examples alone cannot support broad claims of stability across seeds.

The [direct comparisons](../../results/pairwise.json) instead use 12 paired document t tests adjusted together across both panels as specified in the [amendment](../amendments.md). With weights fixed, 8 comparisons pass Holm adjustment. Across training seeds, the smallest two-sided [exact sign test](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm) p-value is 0.25. The distinction reflects different sampling units. Failure to reject does not establish equivalence.

## Additional checks and limits

- The [sensitivity code](../../src/residual_lab/audit_sensitivity.py) sets its crossed variance estimate to at least the larger marginal estimate. The floor changed the estimated standard error for ar.M-J, ar.S, masked.A-J on the story test and masked.S, three_way on transfer. This is a local convention without a coverage guarantee.
- The [verification script](../../scripts/verify_secondary.py) reconstructed the test and transfer contrasts from token scores. Checks included per-seed t statistics, moment and trimming diagnostics, individual document influence, [Wilcoxon signed ranks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html), variance calculations and the hypothetical power scenarios. The same diagnostics covered 55 transfer subgroup rows from the [stored byte mask](../../results/data/transfer-unseen-mask.json) and [document metadata](../../results/data/transfer.json). Subsets change the text distribution and cannot isolate a causal effect of byte coverage.
- For the power cross-check, the square of a noncentral t variate has a [noncentral F distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ncf.html). The calculations assume the observed standardized effect is true. They supply no independent evidence for that assumption. See [Hoenig and Heisey](https://doi.org/10.1198/000313001300339897).
- The [window split](../window-scope.md) conditions on reaching a document boundary. It neither randomizes the position within a story nor identifies a causal effect of position. The [forest plot](../../src/residual_lab/heldout_plot.py) uses a common linear scale and labels the uncertainty as conditional on fixed weights.

## Reproduce

From the locked checkout run the following in PowerShell. The first command after disabling CUDA reads the [run matrix](../../config/runs.csv) and frozen test and transfer log probabilities, then rebuilds this review and the [machine-readable results](../../results/independent-audit/2026-12-29/secondary.json). The [tests](../../tests/test_secondary_influence.py) also use literal deletion and bootstrap counts against separate per-document summaries. No model is run. These checks cannot establish whether the weights generated the original score records.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --frozen python scripts/verify_secondary.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
uv run --frozen python -m pytest -p no:cacheprovider -q tests/test_secondary_influence.py
~~~
