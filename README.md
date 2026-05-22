# Hedging Practices Across Reddit Communities

Code and data for **SPC4004 – Exploring AI**, Assessment 3 (Analyzing Natural
Language Data) at Queen Mary University of London.

See [`REPORT.md`](REPORT.md) for the 498-word write-up. This README documents
how to reproduce the analysis.

## Research question

Do online communities differ in how they hedge claims, and is the *form* of a
hedge (lexical class) systematically related to its syntactic *position* and
pragmatic *function*?

## Headline findings

| Test | Result |
| --- | --- |
| Hedge-class distribution × subreddit | χ² = 32.40, p = 0.0089 |
| Hedge form × syntactic position      | χ² = 270.5, p < 10⁻⁵⁷ |
| Shields appearing sentence-initial   | 69.0% |
| Approximators appearing medial       | 61.4% |
| First-person co-occurrence with shields | 99.1% |

## Dataset

972,353 Reddit comments collected March–April 2026 from `r/news`,
`r/worldnews`, `r/politics`, `r/technology`, `r/games`. After filtering out
`[deleted]`/`[removed]` and comments < 10 words, 741,660 remained, of which
138,095 contained at least one of 21 hedge tokens (Hyland 1998;
Salager-Meyer 1994). A balanced random sample of 100 per subreddit
(n = 500) was drawn with `random_state=42`.

**The 57 MB filtered corpus (`02_all_hedged.csv`) is *not* included in this
repository** — it would publish ~138K raw comments verbatim. The repo ships
the 100-per-subreddit sample (`03_sample_for_manual_check.csv`) plus every
downstream table needed to reproduce the figures. Re-running step 01 against
your own Reddit collection regenerates the full file.

## Reproducing the analysis

```bash
pip install -r requirements.txt

# Edit SOURCE in 01_filter_hedges.py to point at your comment dump
py 01_filter_hedges.py   # -> 02_all_hedged.csv
py 02_sample.py          # -> 03_sample_for_manual_check.csv
py 03_classify.py        # -> 04_*.csv, 05_hedges_chart.png
py 04_advanced.py        # -> 06_*.csv, 07_advanced_analysis.png
py 05_deep_analysis.py   # -> 08_*.csv, 09_deep_analysis.png
py 06_refined_taxonomy.py# -> 10_*.csv, 11_refined_analysis.png
py 07_pragmatics.py      # -> 12_*.csv, 13_pragmatic_analysis.png
```

Steps 04–07 do *not* require step 01 to have run if you start from the
provided `03_sample_for_manual_check.csv`. Step 06 rebuilds the 5-subreddit
sample from `02_all_hedged.csv`, so to reproduce the headline figures from
scratch you need the source corpus.

## Repository contents

```
01_filter_hedges.py        # 972K -> 138K hedged comments
02_sample.py               # 100-per-sub balanced sample
03_classify.py             # 3-class taxonomy + chart
04_advanced.py             # 5 subreddits, chi-square, function tagging
05_deep_analysis.py        # cross-tabs, lexical diversity, Hyland map
06_refined_taxonomy.py     # Salager-Meyer 5-class + position analysis
07_pragmatics.py           # VADER, FTA, first-person, hedge strength
explore_data.py            # one-off corpus sanity check

03_sample_for_manual_check.csv  # 500-row labelled sample
04_*.csv, 06_*.csv, 08_*.csv,
10_*.csv, 12_*.csv              # numeric tables for every figure
*.png                           # generated figures (steps 03-07)
REPORT.md                       # final write-up
```

## AI use

Claude (Anthropic) was used to (a) suggest the Salager-Meyer 1994 five-class
taxonomy after I had roughly three categories of my own, and (b) recommend
chi-square contingency testing for the subreddit × class question. All code
was reviewed and modified; the position-classification heuristic is my own.
See `REPORT.md` for the exact prompts.

## Data privacy

Reddit comments are publicly posted, but as a defensive measure the
publication pipeline strips `u/username` mentions and email addresses from
all free-text columns (see `_sanitize.py` — not included in this repo;
processed CSVs are checked in already scrubbed). Subreddit names are
retained because they are the experimental unit.

## References

- Brown, P. & Levinson, S. (1987). *Politeness: Some Universals in Language
  Usage*. Cambridge University Press.
- Hyland, K. (1998). *Hedging in Scientific Research Articles*.
  John Benjamins.
- Salager-Meyer, F. (1994). Hedges and textual communicative function in
  medical English written discourse. *English for Specific Purposes*,
  13(2), 149–170.

## Author

Vasyl Shcherbatykh — Queen Mary University of London
