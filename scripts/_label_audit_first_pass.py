"""First-pass label-audit annotations by Claude (LLM), from evidence snippets plus full-text checks.

Every row is marked reviewer=claude-first-pass. A human reviewer should confirm or override each row
in results/label_audit/annotations.csv and set reviewer to their own name (docs/label_audit_rubric.md).
Rows not listed here were judged `correct` with no flags.
"""

import pandas as pd

from adaptive_stair.utils.config import REPO_ROOT

# query_uid: (label, alt_section_id, underspecified, title_mismatch, note)
JUDGEMENTS = {
    "education/dev/0": ("correct", "", True, False, "vague: 'the research subject' and whose process are implied"),
    "education/dev/12": ("correct", "", True, False, "'the educator' / 'these techniques' refer to an example not named in the query"),
    "education/dev/70": ("ambiguous", "education/2", False, False, "chapter 2 states the same research question verbatim"),
    "education/train/45": ("correct", "", True, False, "'the educator' refers to an unnamed example"),
    "finance/dev/20": ("ambiguous", "finance/5.4.4", False, False, "same $100,000 five-year 12% bond example in 5.4.1, 5.4.2 and 5.4.4; payment count is identical in each. Answer says 10 payments, text says 11 (incl. principal)"),
    "finance/dev/31": ("correct", "", False, False, "query asks which account 'is increased' but the answer is a credit to Supplies (a decrease): query/answer inconsistent"),
    "finance/dev/47": ("correct", "", False, False, "definition sits in a row titled 'Amortization of an Intangible Asset' (classified balance sheet content): title does not describe it"),
    "finance/dev/141": ("ambiguous", "finance/1.3.7", False, False, "1.3.7 Trial Balance states the same rule"),
    "finance/train/71": ("ambiguous", "finance/1.5.1", False, False, "same account summary table appears in 1.4.5, 1.5.1 and 2.5.2; 1.7.2 also states it"),
    "finance/train/97": ("ambiguous", "finance/6.6", False, True, "evidence precedes the 1.5.4 heading (1.5.3 content); 6.6 Cash Dividends states it too"),
    "finance/train/234": ("correct", "", True, True, "evidence precedes the 2.4.2 heading (2.4.1 Deferred Revenue content); amounts refer to a worked example"),
    "finance/train/439": ("correct", "", False, False, "evidence precedes the 4.5.1 heading but is the introduction of parent 4.5 (no row of its own), same topic: not a title mismatch"),
    "finance/train/450": ("correct", "", True, False, "'the equipment' refers to a worked example"),
    "finance/train/534": ("ambiguous", "finance/5.4.8", False, False, "5.4.8 also defines the classified balance sheet"),
    "finance/train/634": ("correct", "", True, False, "answer is a template placeholder ('$XXX,XXX + $10,000'); the section has the fair-value example"),
    "finance/train/642": ("ambiguous", "finance/4.9.3", False, False, "4.9.3 contains a near-identical sentence"),
    "finance/train/832": ("ambiguous", "finance/7.2.4", True, False, "same comparative balance sheet in 7.2.3 and 7.2.4; 'the comparative balance sheet' is an example"),
    "finance/train/847": ("ambiguous", "finance/7.2.4", True, False, "'Cash received from issuing common stock $20,000' appears in 7.2.3 and 7.2.4"),
    "law/train/181": ("ambiguous", "law/2.1", False, False, "2.1 The Right to Enforce Patents lists the same exclusive rights"),
    "law/train/285": ("correct", "", False, True, "Appeals content stored in the row titled '2.9 Litigation Alternatives' (page-boundary cut)"),
    "law/train/301": ("ambiguous", "law/3.4", False, False, "3.4 Eligible Works lists the categories of works"),
    "law/train/425": ("ambiguous", "law/3.10", False, True, "evidence precedes the 3.11 heading (3.10 content); 3.10 Alternative Forms of Copyright covers Creative Commons"),
    "medicine/dev/113": ("correct", "", True, False, "meta-question about where the text discusses a topic"),
    "natural_sciences/dev/22": ("correct", "", False, False, "paraphrase twin of train/30 (identical answer)"),
    "natural_sciences/train/30": ("correct", "", False, False, "paraphrase twin of dev/22 (identical answer)"),
    "social_sciences/dev/96": ("correct", "", True, False, "'the improvisation' refers to a specific activity"),
    "social_sciences/dev/140": ("ambiguous", "social_sciences/14.2", False, False, "identical 'Before you start' instructions in 14.1 and 14.2"),
    "social_sciences/train/72": ("ambiguous", "social_sciences/7.2", False, False, "7.2 'Understanding Time Signatures again' repeats the table instruction"),
    "social_sciences/train/455": ("correct", "", True, False, "'this activity' is not named in the query"),
    "social_sciences/train/601": ("ambiguous", "social_sciences/5.4", False, False, "5.4 Extractive Listening defines the term"),
}


def main() -> None:
    out_dir = REPO_ROOT / "results" / "label_audit"
    sheet = pd.read_csv(out_dir / "sample.csv", keep_default_na=False, encoding="utf-8")
    unknown = set(JUDGEMENTS) - set(sheet["query_uid"])
    if unknown:
        raise SystemExit(f"judgements for rows not in the sample: {sorted(unknown)}")
    for column, default in (("label", "correct"), ("alt_section_id", ""), ("underspecified", False),
                            ("title_mismatch", False), ("note", ""), ("reviewer", "claude-first-pass")):
        sheet[column] = default
    for uid, (label, alt, underspecified, mismatch, note) in JUDGEMENTS.items():
        row = sheet["query_uid"] == uid
        sheet.loc[row, ["label", "alt_section_id", "underspecified", "title_mismatch", "note"]] = \
            [label, alt, underspecified, mismatch, note]
    sheet.to_csv(out_dir / "annotations.csv", index=False, encoding="utf-8")
    print(sheet["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
