"""Product 29 (multilingual 1-5 star review rating) evaluation sets -> stars/evals/*.parquet (text, stars 1-5). EVAL ONLY, never trained on.
amazon_{en,de,es,fr,ja,zh}: mteb/AmazonReviewsClassification test (5,000 each, balanced; Amazon terms - evaluation only);
yelp_en: Yelp/yelp_review_full test, stratified 5,000 (Yelp dataset terms - evaluation only); allegro_pl: allegro/klej-allegro-reviews
test (1,006; KLEJ, CC-BY-SA-4.0); labr_ar: mohamedadaly/labr test (2,935 Arabic book reviews, balanced).
python stars/build_evals.py"""
import os
import pandas as pd
from huggingface_hub import hf_hub_download
os.makedirs("stars/evals", exist_ok=True)
get = lambda r, f: hf_hub_download(r, f, repo_type="dataset")
for l in ("en", "de", "es", "fr", "ja", "zh"):
    d = pd.read_parquet(get("mteb/AmazonReviewsClassification", f"{l}/test-00000-of-00001.parquet"))
    pd.DataFrame(dict(text=d.text, stars=d.label + 1)).to_parquet(f"stars/evals/amazon_{l}.parquet", index=False)
d = pd.read_parquet(get("Yelp/yelp_review_full", "yelp_review_full/test-00000-of-00001.parquet"))
d = d.groupby("label", group_keys=False).sample(1000, random_state=0)
pd.DataFrame(dict(text=d.text, stars=d.label + 1)).to_parquet("stars/evals/yelp_en.parquet", index=False)
d = pd.read_csv(get("allegro/klej-allegro-reviews", "test.csv"))
pd.DataFrame(dict(text=d.text, stars=d.rating.astype(int))).to_parquet("stars/evals/allegro_pl.parquet", index=False)
d = pd.read_parquet(get("mohamedadaly/labr", "plain_text/test-00000-of-00001.parquet"))
pd.DataFrame(dict(text=d.text, stars=d.label + 1)).to_parquet("stars/evals/labr_ar.parquet", index=False)
for f in sorted(os.listdir("stars/evals")):
    x = pd.read_parquet(f"stars/evals/{f}"); print(f, len(x), x.stars.value_counts().sort_index().to_dict(), round(x.text.str.len().median()))
