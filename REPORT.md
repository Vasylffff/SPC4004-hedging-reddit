# Hedging Practices Across Reddit Communities

**Author:** Vasyl Shcherbatykh
**Module:** SPC4004 – Exploring AI: Understanding and Applications
**Assessment 3 – Analyzing Natural Language Data**
**Word count: 498**

---

## Research Question

Do online communities differ in how they hedge claims, and is the *form* of a hedge (lexical class) systematically related to its syntactic *position* and pragmatic *function*?

## Dataset and Filtering

I used a corpus of 972,353 Reddit comments collected during March–April 2026 from five subreddits (r/news, r/worldnews, r/politics, r/technology, r/games). After removing `[deleted]`/`[removed]` and comments under 10 words, 741,660 remained. Comments containing at least one of 21 hedge tokens (drawn from Hyland 1998 and Salager-Meyer 1994) were retained, yielding 138,095 hedged comments. From these I drew a balanced random sample of 100 comments per subreddit (n = 500). The hedge tokens span Salager-Meyer's five classes: **shields** ("I think", "I believe"), **emotional shields** ("in my opinion", "imo"), **authorial doubt** ("might", "could", "may"), **plausibility** ("probably", "perhaps", "maybe") and **approximators** ("around", "kind of", "somewhat"). Token boundaries were enforced with regex word-boundaries to avoid false matches.

## AI Use

I used Claude (Anthropic) to suggest the Salager-Meyer five-class taxonomy when I had only roughly defined three categories. The exact prompt was: *"What's the standard linguistic taxonomy for hedging in academic literature?"*. I also asked: *"How can I test whether subreddit and hedge category are independent?"*, which produced a chi-square contingency analysis. All code was reviewed and modified — variable names changed, the position-classification heuristic was my own. VADER sentiment scoring used `vaderSentiment 3.3.2` directly.

## Classification and Findings

After classification, 793 hedge instances were tagged across five Salager-Meyer classes. The distribution differed significantly by subreddit (χ² = 32.40, p = 0.0089). r/worldnews used the most authorial-doubt modals (35.7%); r/games used the most approximators (38.4%) and shields (17.9%); r/news used the most plausibility adverbs (26.4%).

The strongest result was that hedge **form predicts syntactic position** (χ² = 270.5, p < 10⁻⁵⁷). Shields appeared sentence-initial in 69.0% of cases — they preface entire claims ("I think *he was wrong*"). Approximators were medial in 61.4% of cases — they modify specific noun phrases internally ("kind of *like*"). First-person pronouns co-occurred with shields 99.1% of the time but only 22.2% of the time with plausibility adverbs, confirming that lexical form indexes subjective stance.

Sentiment patterns also diverged: hedged sentences in r/games scored positive (mean VADER = +0.18, 50% positive polarity), whereas r/politics and r/worldnews scored negative (~−0.08, 40%+ negative). Only 6–10% of hedges co-occurred with face-threatening acts, suggesting Reddit hedging is predominantly **epistemic** (managing truth-claims) rather than **interpersonal** (Brown & Levinson 1987).

## Analysis

Communities select hedges that match their epistemic context: speculative news demands modal hedges; gaming opinion-sharing favours shields and approximators. Crucially, hedge form is *not* arbitrary — it determines syntactic placement and is tightly bound to subjectivity marking. This supports Hyland's (1998) view that hedging is a structured pragmatic resource, not a stylistic ornament.

---

**References**
- Brown, P. & Levinson, S. (1987). *Politeness: Some Universals in Language Usage*. CUP.
- Hyland, K. (1998). *Hedging in Scientific Research Articles*. John Benjamins.
- Salager-Meyer, F. (1994). Hedges and textual communicative function in medical English written discourse. *English for Specific Purposes*, 13(2), 149–170.

**Code and data:** https://github.com/Vasylffff/SPC4004-hedging-reddit
