import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import os

def load_news(path="MINDsmall_train/news.tsv"):
    news = pd.read_csv(path, sep="\t", header=None,
                       names=["news_id","category","subcategory","title","abstract","url","title_entities","abstract_entities"])
    return dict(zip(news["news_id"], news["title"]))  # id → title

def build_user_datasets(news_map, behaviors_path="MINDsmall_train/behaviors.tsv",
                        outdir="user_data", max_users=10):
    os.makedirs(outdir, exist_ok=True)

    users_done = set()
    user_rows = []

    with open(behaviors_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            user = parts[1]
            impressions = parts[4].split()

            if user not in users_done and len(users_done) >= max_users:
                break  # stop as soon as we hit N users

            users_done.add(user)

            for imp in impressions:
                nid, label = imp.split("-")
                if nid in news_map:
                    user_rows.append((user, news_map[nid], int(label)))

    df = pd.DataFrame(user_rows, columns=["user_id","title","label"])

    # Vectorize titles only for these rows
    tfidf = TfidfVectorizer(max_features=500)
    X = tfidf.fit_transform(df["title"])
    features_df = pd.DataFrame(X.toarray(), columns=[f"f{i}" for i in range(X.shape[1])])

    full_df = pd.concat([df[["user_id","label"]].reset_index(drop=True), features_df], axis=1)

    # Save one CSV per user
    for i, (user, g) in enumerate(full_df.groupby("user_id")):
        g.drop(columns=["user_id"]).to_csv(f"{outdir}/user{i+1}.csv", index=False)

if __name__ == "__main__":
    news_map = load_news()
    build_user_datasets(news_map, max_users=10)
