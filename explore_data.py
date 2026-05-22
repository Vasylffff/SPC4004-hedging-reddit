import sys, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p = r"C:/Users/Basyl/OneDrive - Queen Mary, University of London/REdit/data/history/reddit/comment_snapshots.csv"

# Read just key columns to save memory
df = pd.read_csv(p, usecols=['subreddit', 'body', 'body_word_count', 'is_top_level_comment'])
print(f"Total comments: {len(df):,}")
print()

print("Comments per subreddit:")
print(df['subreddit'].value_counts())
print()

print("Word count stats:")
print(df['body_word_count'].describe())
print()

print("Sample comments (5 random):")
for i, row in df.sample(5, random_state=1).iterrows():
    print(f"  [{row['subreddit']}] ({row['body_word_count']} words):", str(row['body'])[:150])
    print()
