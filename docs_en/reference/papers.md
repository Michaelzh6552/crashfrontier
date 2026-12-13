# Papers

Two papers describe the bounds implemented in Crash Frontier. The first derives
the risk-neutral linear program. The second uses conic programs to bound crash
risk under a physical measure.

The risk-neutral calculation uses γ = 0. The physical paper uses γ = 2 as its main
specification and γ = 1 for an investor with log utility.

| Parameter | Paper |
|---|---|
| `gamma=0` | [The Risk-Neutral Crash Frontier](https://arxiv.org/abs/2607.25353), arXiv:2607.25353 |
| `gamma=1`, `gamma=2` | [The Physical Crash Frontier](https://doi.org/10.1016/j.frl.2026.111165), *Finance Research Letters* 115 (2027), 111165 ([arXiv preprint](https://arxiv.org/abs/2608.23274)) |

## Risk-neutral crash frontier

Jirong Zhuang, “[The Risk-Neutral Crash Frontier: Sharp Joint Bounds on
Crash Probability and Conditional Depth from Option Bid-Ask
Quotes](https://arxiv.org/abs/2607.25353),” arXiv:2607.25353.

```text
Zhuang, Jirong. "The Risk-Neutral Crash Frontier: Sharp Joint Bounds on Crash Probability and Conditional Depth from Option Bid-Ask Quotes." arXiv:2607.25353, 2026. https://arxiv.org/abs/2607.25353
```

```bibtex
@misc{zhuang2026riskneutral,
  author        = {Zhuang, Jirong},
  title         = {The Risk-Neutral Crash Frontier: Sharp Joint Bounds on Crash Probability and Conditional Depth from Option Bid-Ask Quotes},
  year          = {2026},
  eprint        = {2607.25353},
  archivePrefix = {arXiv},
  primaryClass  = {q-fin.CP},
  url           = {https://arxiv.org/abs/2607.25353}
}
```

## Physical crash frontier

Jirong Zhuang, “[The Physical Crash Frontier: What Finite Option Quotes
Can and Cannot Reveal](https://doi.org/10.1016/j.frl.2026.111165),”
*Finance Research Letters* 115 (January 2027), Article 111165.
Preprint: [arXiv:2608.23274](https://arxiv.org/abs/2608.23274).

```text
Zhuang, Jirong. "The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal." Finance Research Letters 115 (2027): 111165. https://doi.org/10.1016/j.frl.2026.111165
```

```bibtex
@article{zhuang2027physical,
  author  = {Zhuang, Jirong},
  title   = {The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal},
  journal = {Finance Research Letters},
  volume  = {115},
  pages   = {111165},
  year    = {2027},
  doi     = {10.1016/j.frl.2026.111165},
  url     = {https://doi.org/10.1016/j.frl.2026.111165}
}
```

The free preprint remains available as
[arXiv:2608.23274](https://arxiv.org/abs/2608.23274):

```bibtex
@misc{zhuang2026physical,
  author        = {Zhuang, Jirong},
  title         = {The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal},
  year          = {2026},
  eprint        = {2608.23274},
  archivePrefix = {arXiv},
  primaryClass  = {q-fin.CP},
  url           = {https://arxiv.org/abs/2608.23274}
}
```

The empirical applications use OptionMetrics SPX data. Data preparation is
covered in [Market data](../getting-started/data.md).
