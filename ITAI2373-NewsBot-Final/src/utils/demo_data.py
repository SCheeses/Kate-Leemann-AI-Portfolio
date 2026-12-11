"""Synthetic demo corpus.

Used by the tests and by notebooks when ``NEWSBOT_DEMO=1`` and the BBC CSV is
missing. It checks that code runs; its scores mean nothing about real news and
must never be reported as results.
"""
import random

import pandas as pd

TEMPLATES = {
    "Business": [
        "{org} shares rose after the company reported record quarterly profits and strong sales growth.",
        "The bank said interest rates and inflation would weigh on the economy and consumer spending.",
        "{org} agreed a takeover deal worth $2bn, the firm told investors on the stock market.",
        "Oil prices fell as markets worried about weak demand and falling company earnings.",
    ],
    "Politics": [
        "The prime minister said the government would publish the election manifesto next week.",
        "Labour and the Conservatives clashed in parliament over the budget and tax plans.",
        "{person} told MPs the minister had misled voters about the immigration policy.",
        "The party leader promised new laws on council tax ahead of the general election.",
    ],
    "Sports": [
        "{club} won the match 3-1 as the striker scored twice in the second half.",
        "The coach praised the team after the victory in the cup final at the stadium.",
        "{person} lost the tennis final in straight sets after an injury to his shoulder.",
        "The champions face a difficult league game against their rivals on Saturday.",
    ],
    "Technology": [
        "{org} launched a new mobile phone with faster software and a better camera.",
        "Security experts warned that a computer virus is spreading through email networks.",
        "The broadband network will give users faster internet access and online games.",
        "Researchers built software that lets computers recognise speech and images.",
    ],
    "Entertainment": [
        "The film won best picture at the awards as the actress collected an Oscar.",
        "{person} released a new album and the band will tour in the summer.",
        "The television show drew record audiences for its final episode on Sunday.",
        "Critics praised the director's new movie at the box office this weekend.",
    ],
}
FILL = {"org": ["Microsoft", "Sony Corp", "Barclays Bank", "Google"], "person": ["Tony Blair", "Gordon Brown",
        "Andy Roddick", "Kylie Minogue"], "club": ["Chelsea", "Arsenal", "Liverpool"]}


def make_corpus(n_per_class: int = 14, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for cat, sents in TEMPLATES.items():
        for _ in range(n_per_class):
            picks = [s.format(org=rng.choice(FILL["org"]), person=rng.choice(FILL["person"]),
                              club=rng.choice(FILL["club"])) for s in rng.sample(sents, 3)]
            headline = " ".join(picks[0].rstrip(".").split()[:7])
            rows.append({"content": headline + "\n" + " ".join(picks), "category": cat})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["article_id"] = range(1, len(df) + 1)
    df["date"] = pd.date_range("2025-01-06", periods=len(df), freq="D")
    return df
