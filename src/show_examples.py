import pandas as pd
d = pd.read_csv("results/review_dataset_topic_results/reviews_with_topics.csv", encoding="utf-8-sig")
none = d[d["topic"] == -1]
print(len(none), f"{len(none)/len(d):.1%} of reviews have no topic")
print(none["sentiment"].value_counts(normalize=True).round(3))
print("median words:", none["Review"].str.split().str.len().median())
print(none["Review"].sample(20, random_state=1).to_string())