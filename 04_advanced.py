"""
Step 4: Advanced linguistic analysis.
- All 6 subreddits
- Normalize by comment length
- Chi-square test for significance
- Functional classification (what's being hedged)
"""
import sys, re, pandas as pd
from scipy.stats import chi2_contingency
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"

# Load full filtered set
df = pd.read_csv(f"{OUT_DIR}/02_all_hedged.csv")
print(f"Loaded {len(df):,} hedged comments across all subreddits.")

# Combine 'games' and 'Games' (case difference)
df['subreddit'] = df['subreddit'].str.lower()

# Sample 100 per subreddit (now 6 subs)
SUBS = ['politics', 'technology', 'news', 'worldnews', 'games']
df = df[df['subreddit'].isin(SUBS)]
sample = df.groupby('subreddit', group_keys=False).apply(
    lambda x: x.sample(n=min(100, len(x)), random_state=42)
).reset_index(drop=True)
print(f"Sample size: {len(sample)}")
print(sample['subreddit'].value_counts())
print()

# Hedge categories
EPISTEMIC = {"i think","i believe","i feel","i guess","i suppose","in my opinion","imo"}
MODAL     = {"might","may","could","probably","possibly","perhaps","maybe"}
APPROX    = {"kind of","kinda","sort of","sorta","more or less","around","somewhat"}
ALL = {**{k:"epistemic" for k in EPISTEMIC},
       **{k:"modal" for k in MODAL},
       **{k:"approximator" for k in APPROX}}

def find_hedges(text):
    """Return list of (token, category) tuples found in text."""
    tl = text.lower()
    out = []
    for token, cat in ALL.items():
        for _ in re.finditer(rf"\b{re.escape(token)}\b", tl):
            out.append((token, cat))
    return out

# Build long-form table: one row per hedge instance
records = []
for _, row in sample.iterrows():
    text = str(row['body'])
    hedges = find_hedges(text)
    for token, cat in hedges:
        records.append({
            'subreddit': row['subreddit'],
            'word_count': row['body_word_count'],
            'token': token,
            'category': cat,
            'body': text
        })

H = pd.DataFrame(records)
print(f"Total hedge instances: {len(H)}")
print()

# === 1. Hedge density per 100 words ===
total_words = sample.groupby('subreddit')['body_word_count'].sum()
hedge_counts = H.groupby('subreddit').size()
density = (hedge_counts / total_words * 100).round(2)
print("Hedge density (hedges per 100 words):")
print(density.sort_values(ascending=False))
print()

# === 2. Distribution by category ===
cat_counts = H.groupby(['subreddit', 'category']).size().unstack(fill_value=0)
print("Raw counts by category:")
print(cat_counts)
print()
cat_pct = cat_counts.div(cat_counts.sum(axis=1), axis=0) * 100
print("Percentage distribution:")
print(cat_pct.round(1))
print()

# === 3. Chi-square test ===
print("=== Chi-square test (subreddit x hedge category) ===")
chi2, pval, dof, expected = chi2_contingency(cat_counts.values)
print(f"chi2 = {chi2:.3f}, p = {pval:.4g}, dof = {dof}")
if pval < 0.05:
    print("=> Differences across subreddits are STATISTICALLY SIGNIFICANT (p<0.05)")
else:
    print("=> Differences NOT statistically significant")
print()

# === 4. Functional classification ===
# Heuristic: classify what the hedge is hedging
# - "opinion": comment contains 1st person + opinion verb
# - "prediction": refers to future ("will", "going to", future events)
# - "fact-claim": neither of above
def classify_function(text):
    tl = text.lower()
    has_first_person = bool(re.search(r"\b(i|my|me|we|our|us)\b", tl))
    opinion_verbs = re.search(r"\b(think|believe|feel|reckon|guess|opinion|imo)\b", tl)
    prediction_markers = re.search(r"\b(will|going to|gonna|future|tomorrow|next year|next month)\b", tl)
    if opinion_verbs and has_first_person:
        return "opinion"
    if prediction_markers:
        return "prediction"
    return "fact-claim"

H['function'] = H['body'].apply(classify_function)
fn_counts = H.groupby(['subreddit', 'function']).size().unstack(fill_value=0)
fn_pct = fn_counts.div(fn_counts.sum(axis=1), axis=0) * 100
print("Functional classification - what hedges modify (%):")
print(fn_pct.round(1))
print()

# === 5. Save outputs ===
density.to_csv(f"{OUT_DIR}/06_hedge_density_per_sub.csv")
cat_counts.to_csv(f"{OUT_DIR}/06_category_counts.csv")
cat_pct.to_csv(f"{OUT_DIR}/06_category_pct.csv")
fn_counts.to_csv(f"{OUT_DIR}/06_function_counts.csv")
fn_pct.to_csv(f"{OUT_DIR}/06_function_pct.csv")
H.to_csv(f"{OUT_DIR}/06_full_hedge_table.csv", index=False)

# === 6. Charts ===
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

density.sort_values(ascending=False).plot(kind='bar', ax=axes[0,0], color='steelblue')
axes[0,0].set_title('Hedge density (hedges per 100 words)')
axes[0,0].set_ylabel('Density')
axes[0,0].tick_params(axis='x', rotation=0)

cat_pct.plot(kind='bar', stacked=True, ax=axes[0,1],
             color=['#4C72B0', '#55A868', '#C44E52'])
axes[0,1].set_title('Hedge category distribution by subreddit (%)')
axes[0,1].set_ylabel('Percentage')
axes[0,1].legend(title='Category', bbox_to_anchor=(1.02, 1))
axes[0,1].tick_params(axis='x', rotation=0)

fn_pct.plot(kind='bar', stacked=True, ax=axes[1,0],
            color=['#8172B2', '#CCB974', '#64B5CD'])
axes[1,0].set_title('What hedges modify - functional analysis (%)')
axes[1,0].set_ylabel('Percentage')
axes[1,0].legend(title='Function', bbox_to_anchor=(1.02, 1))
axes[1,0].tick_params(axis='x', rotation=0)

# Top tokens overall
top_tokens = H.groupby('token').size().sort_values(ascending=True).tail(15)
top_tokens.plot(kind='barh', ax=axes[1,1], color='darkseagreen')
axes[1,1].set_title('Top 15 hedge tokens overall')
axes[1,1].set_xlabel('Count')

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/07_advanced_analysis.png", dpi=120, bbox_inches='tight')
print(f"\nChart saved: {OUT_DIR}/07_advanced_analysis.png")
