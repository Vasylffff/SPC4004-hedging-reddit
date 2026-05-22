"""
Step 7: Pragmatic and discourse-level analysis.

Adds:
- Sentiment of hedged sentences (VADER)
- POS context (what's the hedge attached to?)
- Politeness theory: hedge co-occurrence with face-threatening acts (criticism, disagreement)
- N-gram collocations around hedges
- First-person co-occurrence
- Hedge strength scoring
- Negation interaction
"""
import sys, re, pandas as pd
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import chi2_contingency, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"

H = pd.read_csv(f"{OUT_DIR}/10_refined_hedge_table.csv")
print(f"Loaded {len(H):,} hedge instances.\n")

# Hedge strength score (1=mild, 3=strong commitment to uncertainty)
STRENGTH = {
    'shield': 2,           # explicit personal stance
    'emotional-shield': 3, # strongest commitment to subjectivity
    'authorial-doubt': 2,  # epistemic distance
    'plausibility': 1,     # mild uncertainty
    'approximator': 1,     # mild imprecision
}
H['strength'] = H['sm_class'].map(STRENGTH)

# === 1. Sentiment of hedged sentences (VADER) ===
print("=== Sentiment analysis of hedged sentences (VADER) ===")
sia = SentimentIntensityAnalyzer()
H['vader_compound'] = H['sent_text'].apply(lambda t: sia.polarity_scores(str(t))['compound'])
H['sentiment_polarity'] = pd.cut(
    H['vader_compound'],
    bins=[-1.01, -0.05, 0.05, 1.01],
    labels=['negative', 'neutral', 'positive']
)

print("Mean VADER compound score by subreddit:")
print(H.groupby('subreddit')['vader_compound'].mean().round(3))
print()

print("Sentiment polarity of hedged sentences (%):")
sent_dist = H.groupby(['subreddit', 'sentiment_polarity'], observed=True).size().unstack(fill_value=0)
sent_pct = sent_dist.div(sent_dist.sum(axis=1), axis=0) * 100
print(sent_pct.round(1))
print()

# Sentiment by hedge class
print("Mean sentiment by hedge class (do certain hedges accompany negativity?):")
print(H.groupby('sm_class')['vader_compound'].agg(['mean','std','count']).round(3))
print()

# === 2. POS context: what comes after the hedge? (regex-based) ===
print("=== Syntactic context: word category following hedge ===")
# Heuristic POS tagging: classify the word right after the hedge
def next_word_class(token, sent_text):
    sent_lower = str(sent_text).lower()
    # Find token, get next word
    match = re.search(rf"\b{re.escape(token)}\b\s+(\w+)", sent_lower)
    if not match: return "none"
    nw = match.group(1)
    # Heuristic categorization
    if nw in {"a","an","the","this","that","these","those","my","your","his","her","their","our","its"}:
        return "determiner_NP"   # hedge attached to noun phrase
    if nw in {"is","are","was","were","be","been","being","have","has","had","do","does","did"}:
        return "auxiliary_VP"    # hedge attached to clause
    if nw.endswith("ly"):
        return "adverb"
    if nw in {"i","we","you","he","she","they","it"}:
        return "pronoun_subject" # hedge attached to subject clause
    if nw.endswith("ing") or nw.endswith("ed"):
        return "verb_form"
    return "other"

H['next_word_class'] = H.apply(lambda r: next_word_class(r['token'], r['sent_text']), axis=1)
nw_dist = H.groupby(['sm_class','next_word_class']).size().unstack(fill_value=0)
nw_pct = nw_dist.div(nw_dist.sum(axis=1), axis=0) * 100
print(nw_pct.round(1))
print()

# === 3. Politeness / face-threatening acts (FTA) ===
print("=== Politeness: hedges accompanying disagreement/criticism (FTA markers) ===")
# Markers of disagreement / criticism / complaint
FTA_MARKERS = [
    r"\b(no|wrong|stupid|idiot|dumb|moron|bullshit|nonsense|disagree|nope)\b",
    r"\bnot true\b", r"\bnot correct\b", r"\byou'?re wrong\b",
    r"\bdoesn'?t make sense\b", r"\bbad idea\b", r"\bterrible\b", r"\bawful\b",
    r"\bproblem(?:atic)?\b", r"\bissue\b", r"\bfail(?:ed|s|ure)?\b"
]
fta_pattern = re.compile("|".join(FTA_MARKERS), re.IGNORECASE)
H['has_fta'] = H['sent_text'].apply(lambda t: bool(fta_pattern.search(str(t))))

fta_rate = H.groupby('sm_class')['has_fta'].mean() * 100
print("% of each hedge class appearing alongside FTA markers:")
print(fta_rate.round(1))
print()

fta_by_sub = H.groupby('subreddit')['has_fta'].mean() * 100
print("% of hedges co-occurring with FTAs (by subreddit):")
print(fta_by_sub.round(1))
print()

# === 4. First-person pronoun co-occurrence ===
print("=== First-person pronoun in hedged sentences ===")
H['has_first_person'] = H['sent_text'].apply(
    lambda t: bool(re.search(r"\b(i|i'?m|i'?ve|i'?d|i'?ll|me|my|myself)\b",
                              str(t).lower()))
)
fp_rate = H.groupby('sm_class')['has_first_person'].mean() * 100
print("% of hedges in 1st-person sentences (by class):")
print(fp_rate.round(1))
print()

# === 5. Negation interaction ===
print("=== Negation interaction ===")
H['has_negation'] = H['sent_text'].apply(
    lambda t: bool(re.search(r"\b(not|n'?t|never|no|nothing|nobody|none|nor)\b",
                              str(t).lower()))
)
neg_rate = H.groupby('sm_class')['has_negation'].mean() * 100
print("% of hedges in negated sentences (by class):")
print(neg_rate.round(1))
print()

# === 6. Hedge strength by subreddit ===
print("=== Average hedge strength score by subreddit ===")
strength_summary = H.groupby('subreddit')['strength'].agg(['mean','sum','count']).round(2)
strength_summary.columns = ['mean_strength', 'total_strength', 'n_hedges']
print(strength_summary)
print()

# === 7. Common collocations (3-word window after hedge) ===
print("=== Most common 3-word phrases after top hedges ===")
def trigrams_after(token, texts):
    out = Counter()
    for t in texts:
        for m in re.finditer(rf"\b{re.escape(token)}\s+(\w+\s+\w+\s+\w+)", str(t).lower()):
            out[m.group(1)] += 1
    return out

for hedge in ['i think', 'might', 'could', 'probably', 'kind of']:
    texts = H[H['token']==hedge]['sent_text']
    if len(texts)==0: continue
    tris = trigrams_after(hedge, texts)
    print(f"\nAfter '{hedge}':")
    for phrase, c in tris.most_common(5):
        print(f"  {phrase}  ({c})")
print()

# Save
H.to_csv(f"{OUT_DIR}/12_pragmatic_full_table.csv", index=False)
sent_pct.to_csv(f"{OUT_DIR}/12_sentiment_by_subreddit.csv")
nw_pct.to_csv(f"{OUT_DIR}/12_next_word_class.csv")

# === Visualizations ===
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Sentiment polarity
sent_pct.plot(kind='bar', stacked=True, ax=axes[0,0],
              color=['#d62828','#bbbbbb','#2a9d8f'])
axes[0,0].set_title('Sentiment of hedged sentences (VADER)')
axes[0,0].set_ylabel('%')
axes[0,0].legend(title='Polarity', fontsize=8)
axes[0,0].tick_params(axis='x', rotation=20)

# Mean sentiment by hedge class
mean_sent_class = H.groupby('sm_class')['vader_compound'].mean().sort_values()
mean_sent_class.plot(kind='barh', ax=axes[0,1],
                     color=['#d62828' if v<0 else '#2a9d8f' for v in mean_sent_class])
axes[0,1].set_title('Mean sentiment per hedge class')
axes[0,1].set_xlabel('VADER compound score')
axes[0,1].axvline(0, color='black', lw=0.5)

# FTA association
fta_rate.sort_values().plot(kind='barh', ax=axes[0,2], color='#e76f51')
axes[0,2].set_title('Hedge class co-occurring with FTA (%)')
axes[0,2].set_xlabel('% with criticism/disagreement marker')

# First-person rate
fp_rate.sort_values().plot(kind='barh', ax=axes[1,0], color='#457b9d')
axes[1,0].set_title('Hedge class with first-person pronoun (%)')
axes[1,0].set_xlabel('%')

# Negation rate
neg_rate.sort_values().plot(kind='barh', ax=axes[1,1], color='#6c757d')
axes[1,1].set_title('Hedge class with negation (%)')
axes[1,1].set_xlabel('%')

# Hedge strength by subreddit
strength_summary['mean_strength'].sort_values().plot(kind='barh', ax=axes[1,2], color='#264653')
axes[1,2].set_title('Mean hedge strength score by subreddit')
axes[1,2].set_xlabel('Average strength (1-3)')

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/13_pragmatic_analysis.png", dpi=120, bbox_inches='tight')
print(f"Chart saved: {OUT_DIR}/13_pragmatic_analysis.png")
