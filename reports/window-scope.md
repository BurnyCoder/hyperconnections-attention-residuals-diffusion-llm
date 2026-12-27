# What does a continuation score measure?

Only 71 of 2,048 test passages reach the story’s last token. The task measures continuation within a fixed window. The [selection code](../src/residual_lab/corpus.py) chooses one 128-token window from each selected document using a hash. The model receives 96 tokens and scores the following 32. It can start mid-sentence. A window reaches the document boundary if its offset plus its length equals the document's token count. This says nothing about narrative closure.

| Panel | Windows | Starts at first token | Ends at last token | Both | Neither |
| --- | --- | --- | --- | --- | --- |
| validation | 256 | 11 | 6 | 0 | 239 |
| test | 2048 | 69 | 71 | 9 | 1917 |
| transfer | 1024 | 3 | 1 | 0 | 1020 |

The start and end columns include whole documents. See the [validation](../results/data/validation.json), [test](../results/data/test.json) and [web](../results/data/transfer.json) coordinates. A document with L tokens has L − 127 eligible offsets, only one of which reaches the end. Shorter documents therefore have fewer candidate positions. The subsets can differ in length and content.

## Exploratory split of the TinyStories test panel

The [registered endpoint](preregistration.md#primary-endpoint) uses all test windows. We split them after seeing the results to check the scope of the phrase “story endings.” No checkpoints were rerun or selected. For example, block mHC minus hybrid is +0.01421 nats/token at the end and -0.00061 elsewhere. These are descriptive estimates. Different signs alone do not establish an effect of position.

Each cell gives a matched difference in nats/token and a pointwise 95% paired document interval conditional on the trained checkpoints. We average over matched seeds before the [percentile bootstrap](../src/residual_lab/analysis.py). We do not test for differences between groups. The [full-panel contrasts](endpoints.md) remain the basis of the study conclusions.

| Contrast | Reaches document end | Stops earlier |
| --- | --- | --- |
| masked.G | +0.04543 [+0.02461, +0.06553] | +0.03639 [+0.03261, +0.04004] |
| masked.M-J | -0.00565 [-0.02154, +0.00992] | -0.00387 [-0.00709, -0.00061] |
| masked.A-J | +0.01764 [-0.00078, +0.03646] | +0.01064 [+0.00723, +0.01408] |
| masked.S | -0.03345 [-0.05968, -0.00783] | -0.02962 [-0.03423, -0.02491] |
| masked.J-MSAR | +0.00265 [-0.01426, +0.01971] | -0.00636 [-0.01027, -0.00240] |
| masked.A-MSAR | +0.02029 [-0.00001, +0.04089] | +0.00428 [+0.00044, +0.00807] |
| ar.G | +0.02208 [+0.00552, +0.03920] | +0.02534 [+0.02216, +0.02864] |
| ar.M-J | +0.00494 [-0.01175, +0.02217] | +0.00518 [+0.00236, +0.00805] |
| ar.A-J | +0.01808 [+0.00151, +0.03439] | +0.01410 [+0.01104, +0.01730] |
| ar.S | +0.00095 [-0.02277, +0.02490] | -0.00606 [-0.01014, -0.00173] |
| ar.J-MSAR | +0.00106 [-0.01536, +0.01747] | +0.00239 [-0.00091, +0.00572] |
| ar.A-MSAR | +0.01914 [+0.00122, +0.03656] | +0.01649 [+0.01312, +0.01992] |
| block.G | +0.04624 [+0.02891, +0.06352] | +0.03852 [+0.03525, +0.04181] |
| block.M-J | +0.01421 [-0.00284, +0.03080] | -0.00061 [-0.00345, +0.00236] |
| block.A-J | +0.02607 [+0.00991, +0.04230] | +0.02161 [+0.01804, +0.02505] |
| block.S | -0.00596 [-0.02692, +0.01527] | -0.01752 [-0.02217, -0.01290] |
| block.J-MSAR | -0.02118 [-0.04006, -0.00210] | -0.01585 [-0.01930, -0.01240] |
| block.A-MSAR | +0.00489 [-0.01478, +0.02456] | +0.00576 [+0.00202, +0.00942] |
| D | +0.02336 [-0.00173, +0.04775] | +0.01105 [+0.00630, +0.01571] |
| three_way | -0.03439 [-0.06896, +0.00017] | -0.02357 [-0.02994, -0.01740] |
| msar_difference | +0.00159 [-0.02078, +0.02414] | -0.00875 [-0.01378, -0.00363] |
| block_D | +0.02417 [+0.00269, +0.04579] | +0.01318 [+0.00870, +0.01754] |
| block_three_way | -0.00691 [-0.03598, +0.02236] | -0.01147 [-0.01764, -0.00537] |
| block_msar_difference | -0.02224 [-0.04909, +0.00474] | -0.01824 [-0.02307, -0.01348] |

G is plain minus hybrid loss. M, A and J denote mHC, AttnRes and hybrid. Positive M−J and A−J favor the hybrid. Positive J−MSAR and A−MSAR favor MSAR. S is M + A − plain − J. D compares G, three_way compares S and msar_difference compares J−MSAR, each for masked diffusion minus autoregression. The block_ prefix replaces masked with block diffusion.

[Calculation](../src/residual_lab/window_scope.py) · [Per-seed results](../results/independent-audit/window-scope.json) · [Recombination tests](../tests/test_window_scope.py) · [Full estimates](../results/analysis.json)
