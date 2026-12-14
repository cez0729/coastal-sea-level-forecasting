# Which HS-DT score should I use?

The two experiments used different Eta-only runs. Compare each forecast with the HS-DT score from its own experiment.

- [Table 1](expert_comparison.csv) compares the two experts and HS-DT. HS-DT scored 0.735662 across 24 hours.
- [Table 2](c4_components.csv) shows what changed when we adjusted the weights, added a correction or did both. Here the starting score was 0.731914.
- [Sections 6.4 and 6.6](c4_paired_sequence.csv) compare C4 with HS-DT on both station networks. The ten-station comparison was a follow-up.

The [results guide](../../evidence.md) explains how we compared ordinary ensembles and calculated the confidence intervals.

For individual runs, see the [five C4 scores](../c4/five_seed_metrics.csv) and [differences from HS-DT](../c4/five_seed_paired_deltas.csv).
