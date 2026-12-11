"""Reproducible post-discussion verification of clean BM25 & same-checkpoint Pool v1.0.

Usage (from pairs/28-colpali/):
    python testbed/download_papers.py           # downloads the 14 arXiv PDFs -> data/pdfs/
    python testbed/verify_clean_baselines.py    # runs PyMuPDF+\\w+ BM25 & Pool v1.0 testbed.compare

Outputs:
    results/clean_baselines_per_query.csv
    results/clean_baselines_compare.csv
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from rank_bm25 import BM25Okapi

HERE = Path(__file__).resolve().parent
PAIR_ROOT = HERE.parent
DATA_PDFS = PAIR_ROOT / "data" / "pdfs"
OUT_DIR = PAIR_ROOT / "results"

for cand in [HERE, PAIR_ROOT, PAIR_ROOT.parent, PAIR_ROOT.parent.parent]:
    if (cand / "testbed.py").is_file():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        break
import testbed


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int = 5) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in relevant)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def extract_pymupdf_pages(pdf_dir: Path) -> tuple[list[str], list[str]]:
    pdf_files = sorted(pdf_dir.glob("paper_*.pdf"))
    if len(pdf_files) != 14:
        raise FileNotFoundError(
            f"Expected 14 paper_*.pdf files in {pdf_dir} (found {len(pdf_files)}). "
            "Run: python testbed/download_papers.py"
        )
    page_ids: list[str] = []
    texts: list[str] = []
    for pfile in pdf_files:
        doc = pymupdf.open(pfile)
        for idx, page in enumerate(doc):
            page_ids.append(f"{pfile.stem}_page_{idx + 1:03d}")
            texts.append(page.get_text("text"))
        doc.close()
    return page_ids, texts


def run_bm25(
    texts: list[str],
    qdf: pd.DataFrame,
    tokenize_fn,
    single_rels: list[set[int]],
    aud_rels: list[set[int]],
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    bm25 = BM25Okapi([tokenize_fn(t) for t in texts])
    sg, au, top5s = [], [], []
    for i, row in qdf.iterrows():
        scores = bm25.get_scores(tokenize_fn(row["question"]))
        top5 = [int(idx) + 1 for idx in np.argsort(scores)[::-1][:5]]
        top5s.append(top5)
        sg.append(ndcg_at_k(top5, single_rels[i]))
        au.append(ndcg_at_k(top5, aud_rels[i]))
    return np.array(sg), np.array(au), top5s


def main(pdf_dir: Path = DATA_PDFS) -> None:
    qdf = pd.read_csv(HERE / "queries_audited.csv")
    pool_v1_df = pd.read_csv(OUT_DIR / "pool_v1_per_query.csv")
    assert (qdf["qid"].values == pool_v1_df["qid"].values).all(), "qid order mismatch!"

    page_ids, full_texts = extract_pymupdf_pages(pdf_dir)
    assert len(page_ids) == 310, f"Expected 310 pages, got {len(page_ids)}"
    for _, r in qdf.iterrows():
        gp = int(r["global_page_no"])
        assert page_ids[gp - 1] == r["page_id"], (
            f"Alignment mismatch on {r['qid']}: expected {r['page_id']}, got {page_ids[gp - 1]}"
        )

    single_rels = [{int(x)} for x in qdf["global_page_no"]]
    aud_rels = [set(ast.literal_eval(x)) for x in qdf["relevant_pages"]]

    bm_split_sg, bm_split_au, _ = run_bm25(
        full_texts, qdf, lambda s: s.lower().split(), single_rels, aud_rels
    )
    bm_clean_sg, bm_clean_au, bm_clean_top5 = run_bm25(
        full_texts, qdf, lambda s: re.findall(r"\w+", s.lower()), single_rels, aud_rels
    )

    mv_sg = qdf["nDCG@5 Multivector"].to_numpy()
    mv_au = qdf["nDCG@5 Multivector (audited)"].to_numpy()
    mv_colab_sg = pool_v1_df["maxsim_v1_colab_sg"].to_numpy()
    pool_v1_sg = pool_v1_df["pool_v1_sg"].to_numpy()

    per_q = pd.DataFrame({
        "qid": qdf["qid"],
        "question_type": qdf["question_type"],
        "page_id": qdf["page_id"],
        "maxsim_v1_sg": mv_sg,
        "maxsim_v1_aud": mv_au,
        "maxsim_v1_colab_sg": mv_colab_sg,
        "bm25_docling_split_sg": qdf["nDCG@5 BM25"],
        "bm25_docling_split_aud": qdf["nDCG@5 BM25 (audited)"],
        "bm25_pymupdf_split_sg": bm_split_sg,
        "bm25_pymupdf_split_aud": bm_split_au,
        "bm25_pymupdf_clean_sg": bm_clean_sg,
        "bm25_pymupdf_clean_aud": bm_clean_au,
        "bm25_pymupdf_clean_top5": [str(x) for x in bm_clean_top5],
        "pool_v1_sg": pool_v1_sg,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_q.to_csv(OUT_DIR / "clean_baselines_per_query.csv", index=False)

    comp_rows = []
    slices = [("overall", np.ones(len(qdf), dtype=bool))] + [
        (qt, (qdf["question_type"] == qt).to_numpy()) for qt in ["text", "table", "figure"]
    ]
    pairs = [
        ("MaxSim_v1 - BM25_PyMuPDF_split (aud)", mv_au, bm_split_au),
        ("MaxSim_v1 - CleanBM25_PyMuPDF_w+ (aud)", mv_au, bm_clean_au),
        ("MaxSim_v1 - CleanBM25_PyMuPDF_w+ (sg)", mv_sg, bm_clean_sg),
        ("MaxSim_v1(0.686) - Pool_v1 (sg)", mv_sg, pool_v1_sg),
        ("MaxSim_v1_colab(0.662) - Pool_v1 (sg)", mv_colab_sg, pool_v1_sg),
    ]
    for sl_name, mask in slices:
        for label, a, b in pairs:
            res = testbed.compare(a[mask], b[mask], seed=0)
            comp_rows.append({
                "Slice": sl_name,
                "N": int(mask.sum()),
                "Comparison": label,
                "Mean_A": round(float(a[mask].mean()), 4),
                "Mean_B": round(float(b[mask].mean()), 4),
                "Delta": round(float(res["delta"]), 4),
                "CI95_Low": round(float(res["ci95"][0]), 4),
                "CI95_High": round(float(res["ci95"][1]), 4),
                "Paired_t_p": round(float(res["p"]), 4),
                "Sig_0.05": "Yes" if res["p"] < 0.05 else "No",
            })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "clean_baselines_compare.csv", index=False)

    print("=== CLEAN BASELINES VERIFICATION (testbed.compare, seed=0) ===")
    print(comp_df.to_string(index=False))
    print(f"\nSaved: {OUT_DIR / 'clean_baselines_per_query.csv'}")
    print(f"Saved: {OUT_DIR / 'clean_baselines_compare.csv'}")


if __name__ == "__main__":
    pdf_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_PDFS
    main(pdf_arg)
