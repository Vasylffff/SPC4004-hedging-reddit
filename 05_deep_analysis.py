"""
Step 5: Deep linguistic analysis.
- Cross-tabulate hedge category x function (do epistemic always = opinion?)
- Sentence-level examples for each cell
- Lexical diversity (variety of hedge tokens used per subreddit)
- Hyland's hedging taxonomy mapping
- Multi-hedge comments (reinforced uncertainty)
"""
import sys, re, pandas as pd
from scipy.stats import chi2_contingency
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"

# Reload the long-form hedge table from step 4
H = pd.read_csv(f"{OUT_DIR}/06_full_hedge_table.csv")
print(f"Loaded {len(H):,} hedge instances from {H['subreddit'].nunique()} subreddits.\n")

# === 1. Cross-tab: category x function ===
print("=== Cross-tabulation: hedge category x function ===")
xt = pd.crosstab(H['category'], H['function'])
print("Counts:")
print(xt)
print()
xt_pct = xt.div(xt.sum(axis=1), axis=0) * 100
print("Percentages (within each category):")
print(xt_pct.round(1))
print()

# Chi-square: are category and function independent?
chi2, pval, dof, expected = chi2_contingency(xt.values)
print(f"chi-square (category vs function): chi2={chi2:.3f}, p={pval:.4g}")
if pval < 0.001:
    print("=> HIGHLY SIGNIFICANT association: hedge form predicts function")
elif pval < 0.05:
    print("=> Significant")
print()

# === 2. Sentence-level examples per cell (category x function) ===
print("=== Example sentences per cell ===\n")
example_records = []
for cat in H['category'].unique():
    for fn in H['function'].unique():
        subset = H[(H['category']==cat) & (H['function']==fn)]
        if len(subset) == 0: continue
        sample = subset.sample(min(2, len(subset)), random_state=7)
        for _, row in sample.iterrows():
            text = row['body']
            # Find sentence containing the hedge
            sentences = re.split(r'(?<=[.!?])\s+', text)
            hedge_sent = next((s for s in sentences if row['token'] in s.lower()), text[:200])
            short = hedge_sent[:200]
            example_records.append({
                'category': cat,
                'function': fn,
                'subreddit': row['subreddit'],
                'token': row['token'],
                'sentence': short
            })
            print(f"  [{cat} | {fn} | r/{row['subreddit']} | '{row['token']}']")
            print(f"    \"{short}\"\n")

ex_df = pd.DataFrame(example_records)
ex_df.to_csv(f"{OUT_DIR}/08_examples_per_cell.csv", index=False)

# === 3. Lexical diversity ===
# How many DIFFERENT hedge tokens does each subreddit use?
print("=== Lexical diversity of hedge use ===")
diversity = H.groupby('subreddit').agg(
    total_hedges=('token', 'count'),
    unique_tokens=('token', 'nunique')
)
diversity['ttr'] = (diversity['unique_tokens'] / diversity['total_hedges']).round(3)
print(diversity)
print("(TTR = type-token ratio: higher means more varied hedge vocabulary)\n")
diversity.to_csv(f"{OUT_DIR}/08_lexical_diversity.csv")

# === 4. Multi-hedge comments (reinforced uncertainty) ===
print("=== Multi-hedge comments (cumulative hedging) ===")
# Group by source comment (use body text as key)
comment_hedge_counts = H.groupby(['subreddit', 'body']).size().reset_index(name='hedge_count')
heavy_hedgers = comment_hedge_counts[comment_hedge_counts['hedge_count'] >= 3]
print(f"Comments with 3+ hedges: {len(heavy_hedgers)}")
print("\nDistribution of hedge counts per comment:")
print(comment_hedge_counts.groupby('subreddit')['hedge_count'].agg(['mean','max','median']).round(2))
print()

# Show 3 examples of cumulative hedging
print("Example 'reinforced' hedging (comments stacking 3+ hedges):")
for _, row in heavy_hedgers.sample(min(3, len(heavy_hedgers)), random_state=3).iterrows():
    print(f"  [r/{row['subreddit']}] ({row['hedge_count']} hedges):")
    print(f"    \"{row['body'][:300]}...\"\n")

heavy_hedgers.to_csv(f"{OUT_DIR}/08_multi_hedge_comments.csv", index=False)

# === 5. Hyland-style taxonomy mapping ===
# Hyland (1998) classifies hedges as:
# - Reader-oriented (politeness, mitigation): "I think", "I feel", approximators
# - Writer-oriented (epistemic uncertainty): modals "might", "could", "may"
HYLAND_MAP = {
    'epistemic': 'reader-oriented (mitigation)',  # I think / I believe = softening, polite
    'modal': 'writer-oriented (epistemic)',       # might / could = genuine uncertainty
    'approximator': 'content-oriented (vagueness)' # kind of / around = imprecision
}
H['hyland_type'] = H['category'].map(HYLAND_MAP)
hyland_dist = H.groupby(['subreddit', 'hyland_type']).size().unstack(fill_value=0)
hyland_pct = hyland_dist.div(hyland_dist.sum(axis=1), axis=0) * 100
print("=== Hyland's (1998) taxonomy mapping ===")
print(hyland_pct.round(1))
print()
hyland_pct.to_csv(f"{OUT_DIR}/08_hyland_taxonomy.csv")

# === 6. Visualizations ===
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Cross-tab heatmap
import numpy as np
im = axes[0,0].imshow(xt_pct.values, cmap='YlOrRd', aspect='auto')
axes[0,0].set_xticks(range(len(xt_pct.columns)))
axes[0,0].set_xticklabels(xt_pct.columns)
axes[0,0].set_yticks(range(len(xt_pct.index)))
axes[0,0].set_yticklabels(xt_pct.index)
axes[0,0].set_title('Hedge category x function (% within category)')
for i in range(len(xt_pct.index)):
    for j in range(len(xt_pct.columns)):
        axes[0,0].text(j, i, f'{xt_pct.values[i,j]:.0f}%',
                       ha='center', va='center', color='black', fontsize=10)
plt.colorbar(im, ax=axes[0,0], fraction=0.046)

# Lexical diversity
diversity['ttr'].plot(kind='bar', ax=axes[0,1], color='teal')
axes[0,1].set_title('Lexical diversity (type-token ratio)')
axes[0,1].set_ylabel('TTR')
axes[0,1].tick_params(axis='x', rotation=0)

# Hedges per comment distribution
comment_hedge_counts.boxplot(column='hedge_count', by='subreddit', ax=axes[1,0])
axes[1,0].set_title('Hedges per comment')
axes[1,0].set_ylabel('Hedge count')
axes[1,0].set_xlabel('Subreddit')
plt.suptitle('')

# Hyland taxonomy
hyland_pct.plot(kind='bar', stacked=True, ax=axes[1,1],
                color=['#E07A5F', '#81B29A', '#F2CC8F'])
axes[1,1].set_title("Hyland's hedging taxonomy distribution (%)")
axes[1,1].set_ylabel('Percentage')
axes[1,1].legend(title='Type', bbox_to_anchor=(1.02, 1), fontsize=8)
axes[1,1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/09_deep_analysis.png", dpi=120, bbox_inches='tight')
print(f"Chart saved: {OUT_DIR}/09_deep_analysis.png")
