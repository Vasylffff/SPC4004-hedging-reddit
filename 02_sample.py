"""
Step 2: Sample 100 hedged comments per subreddit (politics, technology, news).
Smaller, balanced dataset for manual checking.
"""
import sys, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"
df = pd.read_csv(f"{OUT_DIR}/02_all_hedged.csv")
print(f"Loaded {len(df):,} hedged comments.")

# Pick 3 subreddits for clean comparison
TARGET_SUBS = ['politics', 'technology', 'news']
df = df[df['subreddit'].isin(TARGET_SUBS)]
print(f"After filtering to {TARGET_SUBS}: {len(df):,}")

# Sample 100 per subreddit
sampled = df.groupby('subreddit', group_keys=False).apply(
    lambda x: x.sample(n=100, random_state=42)
).reset_index(drop=True)

print(f"\nFinal sample size: {len(sampled)}")
print(sampled['subreddit'].value_counts())
print()

# Add empty columns for manual review
sampled['hedge_keep'] = ''       # mark Y/N after manual check
sampled['hedge_real_type'] = ''  # epistemic / modal / approximator (after manual)
sampled['hedges_what'] = ''      # what is being hedged: opinion / fact / prediction
sampled['notes'] = ''

# Save
out = f"{OUT_DIR}/03_sample_for_manual_check.csv"
sampled.to_csv(out, index=False)
print(f"Saved to {out}")
print("\n3 random examples to look at:")
for _, row in sampled.sample(3, random_state=1).iterrows():
    print(f"  [{row['subreddit']}] [{row['hedge_categories']}]")
    print(f"    {row['body'][:200]}")
    print()
