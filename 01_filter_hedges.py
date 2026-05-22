"""
Step 1: Filter comments containing hedge words.
Takes 972K comments -> keeps only ones with hedges.
"""
import sys, re, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

# Path to your existing Reddit data
SOURCE = r"C:/Users/Basyl/OneDrive - Queen Mary, University of London/REdit/data/history/reddit/comment_snapshots.csv"
OUT_DIR = r"C:/Users/Basyl/study/SPC4004_Exploring_AI/language_project"

# Hedge categories
EPISTEMIC = [r"\bi think\b", r"\bi believe\b", r"\bi feel\b", r"\bi guess\b", r"\bi suppose\b", r"\bin my opinion\b", r"\bimo\b"]
MODAL     = [r"\bmight\b", r"\bmay\b", r"\bcould\b", r"\bprobably\b", r"\bpossibly\b", r"\bperhaps\b", r"\bmaybe\b"]
APPROX    = [r"\bkind of\b", r"\bkinda\b", r"\bsort of\b", r"\bsorta\b", r"\bmore or less\b", r"\baround\b", r"\bsomewhat\b"]

ALL_HEDGES = EPISTEMIC + MODAL + APPROX
HEDGE_REGEX = re.compile("|".join(ALL_HEDGES), re.IGNORECASE)

def categorize(text):
    """Return list of hedge categories present in the comment."""
    text_lower = text.lower()
    cats = []
    if any(re.search(p, text_lower) for p in EPISTEMIC): cats.append("epistemic")
    if any(re.search(p, text_lower) for p in MODAL): cats.append("modal")
    if any(re.search(p, text_lower) for p in APPROX): cats.append("approximator")
    return ",".join(cats)

# Read only relevant columns to save memory
print("Loading comments...")
df = pd.read_csv(SOURCE, usecols=['subreddit', 'body', 'body_word_count', 'is_top_level_comment'])
print(f"Total comments loaded: {len(df):,}")

# Drop deleted/removed and very short comments
df = df[~df['body'].isin(['[removed]', '[deleted]'])]
df = df[df['body_word_count'] >= 10]
df = df.dropna(subset=['body'])
print(f"After removing deleted/short: {len(df):,}")

# Keep only comments with at least one hedge
mask = df['body'].str.contains(HEDGE_REGEX, na=False)
hedged = df[mask].copy()
print(f"Comments with hedges: {len(hedged):,}")

# Tag categories
hedged['hedge_categories'] = hedged['body'].apply(categorize)

# Show breakdown
print("\nHedged comments per subreddit:")
print(hedged['subreddit'].value_counts())

# Save full filtered set
out_path = f"{OUT_DIR}/02_all_hedged.csv"
hedged.to_csv(out_path, index=False)
print(f"\nSaved {len(hedged):,} hedged comments to {out_path}")
