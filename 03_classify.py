"""
Step 3: Linguistic classification of hedges in the 300-row sample.
Counts hedge types per subreddit and generates a chart.
"""
import sys, re, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')

OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"
df = pd.read_csv(f"{OUT_DIR}/03_sample_for_manual_check.csv")
print(f"Loaded {len(df)} sampled comments.")

# Hedge categories with regex
EPISTEMIC = {
    "i think": r"\bi think\b",
    "i believe": r"\bi believe\b",
    "i feel": r"\bi feel\b",
    "i guess": r"\bi guess\b",
    "i suppose": r"\bi suppose\b",
    "in my opinion": r"\bin my opinion\b",
    "imo": r"\bimo\b",
}
MODAL = {
    "might": r"\bmight\b",
    "may": r"\bmay\b",
    "could": r"\bcould\b",
    "probably": r"\bprobably\b",
    "possibly": r"\bpossibly\b",
    "perhaps": r"\bperhaps\b",
    "maybe": r"\bmaybe\b",
}
APPROX = {
    "kind of": r"\bkind of\b",
    "kinda": r"\bkinda\b",
    "sort of": r"\bsort of\b",
    "sorta": r"\bsorta\b",
    "more or less": r"\bmore or less\b",
    "around": r"\baround\b",
    "somewhat": r"\bsomewhat\b",
}
ALL = {**{k: ("epistemic", v) for k, v in EPISTEMIC.items()},
       **{k: ("modal", v) for k, v in MODAL.items()},
       **{k: ("approximator", v) for k, v in APPROX.items()}}

# Count individual hedges per comment
records = []
for _, row in df.iterrows():
    text = str(row['body']).lower()
    for token, (cat, pattern) in ALL.items():
        n = len(re.findall(pattern, text))
        if n > 0:
            records.append({
                'subreddit': row['subreddit'],
                'token': token,
                'category': cat,
                'count': n
            })

hedge_df = pd.DataFrame(records)
print(f"Total hedge instances found: {hedge_df['count'].sum()}")
print()

# Summary 1: hedges per subreddit per category
summary = hedge_df.groupby(['subreddit', 'category'])['count'].sum().unstack(fill_value=0)
print("Hedge counts by subreddit and category:")
print(summary)
print()

# Normalize to % within each subreddit
summary_pct = summary.div(summary.sum(axis=1), axis=0) * 100
print("Hedge distribution (% within subreddit):")
print(summary_pct.round(1))
print()

# Summary 2: top tokens per subreddit
print("Top 5 hedge tokens per subreddit:")
for sub in df['subreddit'].unique():
    sub_top = hedge_df[hedge_df['subreddit']==sub].groupby('token')['count'].sum().sort_values(ascending=False).head(5)
    print(f"\n  {sub}:")
    for t, c in sub_top.items():
        print(f"    {t}: {c}")

# Save tables
summary.to_csv(f"{OUT_DIR}/04_hedge_counts_by_subreddit.csv")
summary_pct.to_csv(f"{OUT_DIR}/04_hedge_pct_by_subreddit.csv")
hedge_df.to_csv(f"{OUT_DIR}/04_all_hedge_instances.csv", index=False)

# Make a stacked bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

summary.plot(kind='bar', stacked=True, ax=axes[0],
             color=['#4C72B0', '#55A868', '#C44E52'])
axes[0].set_title('Hedge counts by subreddit (raw)')
axes[0].set_ylabel('Count')
axes[0].set_xlabel('Subreddit')
axes[0].legend(title='Category')
axes[0].tick_params(axis='x', rotation=0)

summary_pct.plot(kind='bar', stacked=True, ax=axes[1],
                 color=['#4C72B0', '#55A868', '#C44E52'])
axes[1].set_title('Hedge distribution by subreddit (%)')
axes[1].set_ylabel('Percentage')
axes[1].set_xlabel('Subreddit')
axes[1].legend(title='Category')
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05_hedges_chart.png", dpi=120)
print(f"\nChart saved to {OUT_DIR}/05_hedges_chart.png")
