"""
Step 6: Refined linguistic analysis with proper taxonomy.

Salager-Meyer (1994) hedging taxonomy - 5 classes:
1. SHIELDS - epistemic verbs ("I think", "suggest", "appear")
2. APPROXIMATORS - quantity/degree ("about", "around", "somewhat")
3. AUTHORIAL DOUBT - modal verbs ("might", "may", "could")
4. PLAUSIBILITY - epistemic adverbs ("probably", "possibly", "perhaps")
5. EMOTIONAL SHIELDS - subjectivisers ("I feel", "in my opinion")

Plus:
- Position analysis (initial vs medial hedge placement)
- Compound hedges (stacked uncertainty markers)
- Authorial repetition patterns
- Sentence-final particles
"""
import sys, re, pandas as pd
from collections import Counter
from scipy.stats import chi2_contingency
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"

# Refined Salager-Meyer taxonomy
SHIELDS         = {"i think", "i believe", "i suppose", "i guess"}    # epistemic verbs
APPROXIMATORS   = {"around", "about", "kind of", "kinda", "sort of", "sorta", "somewhat", "more or less"}
AUTHORIAL_DOUBT = {"might", "may", "could"}                            # modals
PLAUSIBILITY    = {"probably", "possibly", "perhaps", "maybe"}         # adverbs
EMOTIONAL       = {"i feel", "in my opinion", "imo"}                   # subjectivisers

TAXONOMY = (
    {**{k: "shield" for k in SHIELDS},
     **{k: "approximator" for k in APPROXIMATORS},
     **{k: "authorial-doubt" for k in AUTHORIAL_DOUBT},
     **{k: "plausibility" for k in PLAUSIBILITY},
     **{k: "emotional-shield" for k in EMOTIONAL}}
)

# Reload sample
sample = pd.read_csv(f"{OUT_DIR}/03_sample_for_manual_check.csv")
# We need full 5-subreddit sample - rebuild from filtered set
df_full = pd.read_csv(f"{OUT_DIR}/02_all_hedged.csv")
df_full['subreddit'] = df_full['subreddit'].str.lower()
SUBS = ['politics', 'technology', 'news', 'worldnews', 'games']
df_full = df_full[df_full['subreddit'].isin(SUBS)]
sample = df_full.groupby('subreddit', group_keys=False).apply(
    lambda x: x.sample(n=min(100, len(x)), random_state=42)
).reset_index(drop=True)
print(f"Sample: {len(sample)} comments across 5 subreddits.\n")

# Build long-form table with refined classification
records = []
for idx, row in sample.iterrows():
    text = str(row['body'])
    text_lower = text.lower()
    sentences = re.split(r'(?<=[.!?])\s+', text)

    # Find each hedge instance
    for token, sm_class in TAXONOMY.items():
        for m in re.finditer(rf"\b{re.escape(token)}\b", text_lower):
            pos = m.start()

            # Find which sentence the hedge is in
            char_count = 0
            sent_idx = 0
            sent_pos = 0  # position within sentence
            for i, s in enumerate(sentences):
                if pos < char_count + len(s):
                    sent_idx = i
                    sent_pos = pos - char_count
                    break
                char_count += len(s) + 1

            sent_text = sentences[sent_idx] if sent_idx < len(sentences) else ""
            sent_len = max(1, len(sent_text))
            relative_pos = sent_pos / sent_len  # 0=start, 1=end

            # Position class
            if relative_pos < 0.2:
                pos_class = "initial"
            elif relative_pos > 0.8:
                pos_class = "final"
            else:
                pos_class = "medial"

            records.append({
                'comment_id': idx,
                'subreddit': row['subreddit'],
                'word_count': row['body_word_count'],
                'token': token,
                'sm_class': sm_class,
                'sent_text': sent_text[:200],
                'relative_pos': round(relative_pos, 3),
                'position_class': pos_class
            })

H = pd.DataFrame(records)
print(f"Total hedge instances: {len(H)}\n")

# === 1. Salager-Meyer taxonomy distribution ===
print("=== Salager-Meyer (1994) hedge classes by subreddit (%) ===")
sm_counts = H.groupby(['subreddit', 'sm_class']).size().unstack(fill_value=0)
sm_pct = sm_counts.div(sm_counts.sum(axis=1), axis=0) * 100
print(sm_pct.round(1))
print()

# Chi-square
chi2, pval, dof, _ = chi2_contingency(sm_counts.values)
print(f"Chi-square (5-class taxonomy): chi2={chi2:.3f}, p={pval:.4g}\n")

# === 2. Position analysis ===
print("=== Position of hedge in sentence (%) ===")
pos_counts = H.groupby(['subreddit', 'position_class']).size().unstack(fill_value=0)
pos_pct = pos_counts.div(pos_counts.sum(axis=1), axis=0) * 100
print(pos_pct.round(1))
print()
chi2_p, pval_p, _, _ = chi2_contingency(pos_counts.values)
print(f"Chi-square (position): chi2={chi2_p:.3f}, p={pval_p:.4g}\n")

# === 3. Position by hedge class ===
print("=== Position pattern per hedge class (%) ===")
class_pos = H.groupby(['sm_class', 'position_class']).size().unstack(fill_value=0)
class_pos_pct = class_pos.div(class_pos.sum(axis=1), axis=0) * 100
print(class_pos_pct.round(1))
print()

# === 4. Compound hedges (multiple in same sentence) ===
print("=== Compound hedging within single sentences ===")
sent_hedges = H.groupby(['comment_id', 'sent_text']).agg(
    n_hedges=('token', 'count'),
    classes=('sm_class', lambda x: list(x)),
    tokens=('token', lambda x: list(x))
).reset_index()
compound = sent_hedges[sent_hedges['n_hedges'] >= 2]
print(f"Sentences with 2+ hedges: {len(compound)}")

# Most common pairs
pair_counter = Counter()
for _, row in compound.iterrows():
    classes = row['classes']
    for i in range(len(classes)):
        for j in range(i+1, len(classes)):
            pair = tuple(sorted([classes[i], classes[j]]))
            pair_counter[pair] += 1
print("\nMost common hedge-class co-occurrence pairs:")
for pair, count in pair_counter.most_common(10):
    print(f"  {pair[0]} + {pair[1]}: {count}")
print()

# === 5. Hedge-density vs comment length ===
import numpy as np
print("=== Comment length vs hedge density ===")
comment_stats = sample.copy()
comment_stats['n_hedges'] = comment_stats.index.map(
    H.groupby('comment_id').size().to_dict()
).fillna(0).astype(int)
comment_stats['density'] = comment_stats['n_hedges'] / comment_stats['body_word_count'] * 100
print("Pearson correlation (word_count, n_hedges):")
corr_pearson = comment_stats[['body_word_count', 'n_hedges']].corr().iloc[0,1]
print(f"  r = {corr_pearson:.3f}")
print()

# === 6. Most repeated tokens by subreddit ===
print("=== Most-repeated single tokens (top per subreddit) ===")
for sub in sorted(H['subreddit'].unique()):
    sub_top = H[H['subreddit']==sub].groupby('token').size().sort_values(ascending=False).head(3)
    print(f"  {sub}: {dict(sub_top)}")
print()

# === Save outputs ===
sm_pct.to_csv(f"{OUT_DIR}/10_salager_meyer_pct.csv")
sm_counts.to_csv(f"{OUT_DIR}/10_salager_meyer_counts.csv")
pos_pct.to_csv(f"{OUT_DIR}/10_position_pct.csv")
class_pos_pct.to_csv(f"{OUT_DIR}/10_class_position.csv")
compound.to_csv(f"{OUT_DIR}/10_compound_hedges.csv", index=False)
H.to_csv(f"{OUT_DIR}/10_refined_hedge_table.csv", index=False)

# === Visualization ===
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Salager-Meyer 5-class
sm_pct.plot(kind='bar', stacked=True, ax=axes[0,0],
            color=['#264653','#2a9d8f','#e9c46a','#f4a261','#e76f51'])
axes[0,0].set_title('Salager-Meyer (1994) hedge classes by subreddit')
axes[0,0].set_ylabel('%')
axes[0,0].legend(title='Class', bbox_to_anchor=(1.02, 1), fontsize=8)
axes[0,0].tick_params(axis='x', rotation=0)

# Position
pos_pct.plot(kind='bar', stacked=True, ax=axes[0,1],
             color=['#1d3557','#457b9d','#a8dadc'])
axes[0,1].set_title('Hedge position within sentence (%)')
axes[0,1].set_ylabel('%')
axes[0,1].legend(title='Position', bbox_to_anchor=(1.02, 1), fontsize=8)
axes[0,1].tick_params(axis='x', rotation=0)

# Position by class
class_pos_pct.plot(kind='bar', stacked=True, ax=axes[1,0],
                   color=['#1d3557','#457b9d','#a8dadc'])
axes[1,0].set_title('Position pattern per hedge class (%)')
axes[1,0].set_ylabel('%')
axes[1,0].legend(title='Position', bbox_to_anchor=(1.02, 1), fontsize=8)
axes[1,0].tick_params(axis='x', rotation=20)

# Density vs length
axes[1,1].scatter(comment_stats['body_word_count'], comment_stats['n_hedges'],
                  alpha=0.4, s=20)
axes[1,1].set_xlabel('Comment word count')
axes[1,1].set_ylabel('Number of hedges')
axes[1,1].set_title(f'Comment length vs hedges (Pearson r = {corr_pearson:.2f})')
axes[1,1].set_xscale('log')

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/11_refined_analysis.png", dpi=120, bbox_inches='tight')
print(f"\nChart: {OUT_DIR}/11_refined_analysis.png")
