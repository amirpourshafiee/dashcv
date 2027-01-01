# Experiments

**Many scripts use `views`, which was removed on 2026-12-30** (a patent may cover it, see [the writeup](../docs/writeup.md#what-did-not-work)), so those rows cannot be made again with today's code. They are kept as they ran.

Most were written while the code was private; "sales material" in a rule means any public claim.

Each folder has the rule, written before the scores, then the data and the result. The results together: [the writeup](../docs/writeup.md). In the order they were made:

| folder | question | answer |
|---|---|---|
| [colmap_accurate](colmap_accurate/README.md) | Does match growing help COLMAP? | No reliable gain, left out |
| [colmap_headings](colmap_headings/README.md) | Can each photo be described once at any rotation? | Yes, in about half the time |
| [openmvg](openmvg/README.md) | Is matching quicker than OpenMVG's? | About the same, after a [fairer test](openmvg/fairer.md) |
| [hard_pairs](hard_pairs/README.md) | Is DASH worth it on difficult pairs? | Passed, but the pairs favoured DASH |
| [whole_job](whole_job/README.md) | Is a whole drone job quicker or more exact than with OpenMVG? | One win in four: leave drone mapping |
| [unseen](unseen/README.md) | Does it hold on new benchmarks? | No, behind the neural matchers |
| [the iPhone app](../apps/speedtest/README.md) | Is it twice as fast as XFeat with LighterGlue? | No, 1.6 times |
| [phone2](phone2/README.md) | New photos, then LoMa on a processor and on an iPhone, four tests | No case against XFeat in both places, none against LoMa |
| [descriptor_speed](descriptor_speed/README.md) | Can descriptors be 25% faster with the same output? | 5 to 14% on x86 |
| [embedded](embedded/README.md) | Is there a better mode for devices with only a processor? | Yes, also without viewpoint correction |
