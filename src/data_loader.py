"""Read the review CSV, clean the text and prepare the sentiment labels.

Used by every other script, so the cleaning rules live in ONE place.

Labels
------
* If the CSV has a `sentiment` column, it is used.
* Otherwise the label is derived from `Product_rating`
  (1-2 negative, 3 neutral, 4-5 positive). This replaces the old
  add_sentiment_from_rating.py script.
* If the CSV also has a `gold_sentiment` column (labels written by people who
  read the review text), those labels replace the star-derived ones for the
  rows that have them. Run `annotation_tools.py` to create that column.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LABEL_ORDER = ["negative", "neutral", "positive"]
DEFAULT_TEXT_COLUMN = "Review"
DEFAULT_LABEL_COLUMN = "sentiment"
RATING_COLUMN = "Product_rating"
GOLD_COLUMN = "gold_sentiment"
RATING_TO_SENTIMENT = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}

# ----------------------------------------------------------------------------
# Romanized Nepali has no standard spelling. These are the most common
# variants; each one is mapped to a single spelling. Add more pairs by putting
# a file  data/variant_map.csv  (columns: variant,canonical)  in the project.
# ----------------------------------------------------------------------------
SEED_VARIANTS = {
    "cha": ["xa", "chha", "xha", "chaa"],
    "chaina": ["xaina", "xoina", "chhaina", "xina", "xaena", "chaena"],
    "raicha": ["raixa", "raexa", "rahexa", "raichha", "rahecha"],
    "huncha": ["hunxa", "hunchha", "huxa"],
    "hudaina": ["hundaina", "hudina", "hudaena"],
    "hoina": ["hoena", "hoinaa"],
    "ramro": ["ramrai", "ramrei", "ramroi", "ramri", "ramari", "raamro", "ramrro", "ramrao", "ramroo"],
    "dherai": ["derai", "dherrii", "dherii", "dherrai", "dhere"],
    "ekdam": ["yekdam", "ekdamai", "yekdamai", "ekdamm", "ekfam", "ekdum"],
    "babal": ["bawal", "baball", "babaal", "babbal", "bawaal"],
    "dami": ["dammi", "damii", "dammm", "damai", "dammy"],
    "lagyo": ["laagyo", "lagiyo", "lagyoo"],
    "bhayo": ["vayo", "vaio", "bhaio", "vyo"],
    "bhako": ["vako", "vayeko", "bhayeko", "vaeko", "bhaeko"],
    "sabai": ["saboi", "sabei", "sabaai"],
    "pani": ["pni", "paani", "pnii"],
    "paxi": ["pachi", "pachhi"],
    "garxu": ["garchu", "garchhu"],
    "malai": ["malaai", "mlai"],
    "hajur": ["hjr", "hajar"],
}
VARIANT_MAP = {v: c for c, vs in SEED_VARIANTS.items() for v in vs}

_EXTRA_VARIANTS = PROJECT_ROOT / "data" / "variant_map.csv"
if _EXTRA_VARIANTS.exists():
    _extra = pd.read_csv(_EXTRA_VARIANTS, dtype=str, encoding="utf-8-sig").fillna("")
    VARIANT_MAP.update(dict(zip(_extra["variant"], _extra["canonical"])))

# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?977[\s-]?)?(?:9[78]\d[\s-]?\d{3}[\s-]?\d{4}|\d{7,})(?!\d)"
)
REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")   # gooood -> good
SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+")


def clean_text(value):
    """Light cleaning. Keeps case, negations, stopwords and Devanagari text.

    This is the text given to the transformer and to the topic tokenizer.
    """
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = PHONE_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    return SPACE_RE.sub(" ", text).strip()


def normalize_variants(text):
    """Lowercase, drop apostrophes (don't -> dont) and merge spelling variants.

    Used by the TF-IDF models and by the topic tokenizer. Negations such as
    "chaina" and "not" are NOT removed here.
    """
    text = str(text).lower().replace("\u2019", "'").replace("'", "")
    return _WORD_RE.sub(lambda m: VARIANT_MAP.get(m.group(0), m.group(0)), text)


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------
def sentiment_from_rating(ratings):
    """Turn star ratings into negative / neutral / positive."""
    numbers = pd.to_numeric(ratings, errors="coerce")
    bad = numbers.isna() | ~numbers.isin(RATING_TO_SENTIMENT)
    if bad.any():
        values = ratings[bad].drop_duplicates().tolist()
        raise ValueError(f"'{RATING_COLUMN}' must contain only ratings 1-5. Invalid: {values[:10]}")
    return numbers.astype(int).map(RATING_TO_SENTIMENT)


def read_reviews(path):
    """Read the CSV, trying UTF-8 with and without a BOM."""
    return pd.read_csv(path, encoding="utf-8-sig")


def load_dataset(path, text_column=DEFAULT_TEXT_COLUMN,
                 label_column=DEFAULT_LABEL_COLUMN, gold_column=GOLD_COLUMN):
    """Return (clean_data, label_source).

    clean_data columns: text, label, is_gold, and Product / Category when the
    CSV has them (useful for error analysis).
    """
    path = Path(path)
    data = read_reviews(path)
    if text_column not in data.columns:
        raise ValueError(f"Text column '{text_column}' not found. Columns: {list(data.columns)}")

    # 1) labels from the sentiment column, or from the star rating
    if label_column in data.columns:
        labels = data[label_column].astype("string").str.strip().str.lower()
        label_source = "provided_labels"
    elif RATING_COLUMN in data.columns:
        labels = sentiment_from_rating(data[RATING_COLUMN]).astype("string")
        label_source = "rating_derived"
    else:
        raise ValueError(f"Need a '{label_column}' column or a '{RATING_COLUMN}' column.")

    # 2) hand-labelled (gold) rows override the star-derived label
    is_gold = pd.Series(False, index=data.index)
    if gold_column in data.columns:
        gold = data[gold_column].astype("string").str.strip().str.lower()
        has_gold = gold.notna() & (gold != "")
        if (has_gold & ~gold.isin(LABEL_ORDER)).any():
            raise ValueError(f"'{gold_column}' may only contain {LABEL_ORDER} or be empty.")
        labels = labels.where(~has_gold, gold)
        is_gold = has_gold
        if has_gold.any():
            label_source += "+gold"

    if (~labels.isin(LABEL_ORDER)).any():
        raise ValueError("The sentiment column has missing or invalid values. "
                         f"Only {LABEL_ORDER} are allowed.")

    clean = pd.DataFrame({
        "text": data[text_column].map(clean_text),
        "label": labels.astype(str),
        "is_gold": is_gold.astype(bool),
    })
    for extra in ("Product", "Category"):
        if extra in data.columns:
            clean[extra] = data[extra].astype(str)

    start = len(clean)
    clean = clean[clean["text"] != ""]
    after_empty = len(clean)

    # 3) remove duplicates, but only the ones that are really re-submissions:
    #    same product + same text + at least 3 words. Short reviews such as
    #    "good" or "nice" are written separately by many buyers and are kept.
    n_words = clean["text"].str.split().str.len()
    key_columns = (["Product"] if "Product" in clean.columns else []) + ["text_key", "label"]
    clean = clean.assign(text_key=clean["text"].str.lower().str.replace(r"\W+", " ", regex=True))
    ordered = clean.sort_values("is_gold", ascending=False, kind="stable")   # keep gold rows
    duplicate = ordered.duplicated(subset=key_columns, keep="first") & (n_words.loc[ordered.index] >= 3)
    clean = ordered[~duplicate].sort_index().drop(columns="text_key").reset_index(drop=True)

    print(f"Reviews read: {start} | after removing empty: {after_empty} | "
          f"after removing duplicates: {len(clean)} | hand-labelled: {int(clean['is_gold'].sum())}")
    if clean.empty:
        raise ValueError("No usable review text and labels were found.")
    if clean["label"].nunique() < 2:
        raise ValueError("At least two sentiment classes are needed for training.")
    return clean, label_source