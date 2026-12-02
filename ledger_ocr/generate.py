# fake capital budget pages: 12 projects x FY27-FY31 + TOTAL, last row = PAGE TOTAL
# (in $000s, roughly what the CIP/CEB tables look like)
import numpy as np
import pandas as pd

YEARS = ["FY27", "FY28", "FY29", "FY30", "FY31"]
COLUMNS = YEARS + ["TOTAL"]
ROWS_PER_PAGE = 12


def make_pages(n_pages, seed=0):
    rng = np.random.default_rng(seed)
    records = []
    for page in range(n_pages):
        for row in range(ROWS_PER_PAGE):
            scale = rng.lognormal(mean=7.5, sigma=1.1)  # project size, lognormal so a few are huge
            profile = rng.dirichlet(np.ones(5) * 1.5)  # split across the 5 years
            values = np.round(scale * 5 * profile).astype(int)
            values[rng.random(5) < 0.12] = 0  # some years = 0, like real CIP tables
            records.append({"page": page, "row": row, "project": f"CP-{rng.integers(1000, 9999)}",
                            **dict(zip(YEARS, values)), "TOTAL": int(values.sum())})
    df = pd.DataFrame(records)
    totals = df.groupby("page")[COLUMNS].sum().reset_index()
    totals["row"], totals["project"] = ROWS_PER_PAGE, "PAGE TOTAL"
    return pd.concat([df, totals], ignore_index=True).sort_values(["page", "row"]).reset_index(drop=True)
