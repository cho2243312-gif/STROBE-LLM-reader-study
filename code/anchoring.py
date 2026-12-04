from pathlib import Path
import pandas as pd, numpy as np
O = Path(__file__).resolve().parents[1] / 'results'
R = pd.read_csv(O / 'phase3_readers.csv', keep_default_na=False)
papers = sorted(R.paper.unique())
rng = np.random.default_rng(20261118)
C = rng.multinomial(100, [0.01] * 100, 20000)
rows = []
for erroneous in [False, True]:
    rates = []
    for mode in ['AI-assisted', 'Standalone']:
        a = R[(R['mode'] == mode) & R.route & (R.modal != 'Indeterminate')]
        a = a[a.modal != a.ref] if erroneous else a
        g = a.assign(same=(a.response == a.modal).astype(int)).groupby('paper').agg(num=('same', 'sum'), den=('same', 'size')).reindex(papers, fill_value=0)
        rates.append(C @ g.num.values / (C @ g.den.values))
    d = rates[0] - rates[1]
    rows.append({'subset': 'incorrect suggestion' if erroneous else 'all unique suggestions', 'B': 20000, 'seed': 20261118, 'ci_low': np.quantile(d, 0.025), 'ci_high': np.quantile(d, 0.975), 'p_two_sided': min(1, 2 * (min(sum(d <= 0), sum(d >= 0)) + 1) / 20001)})
pd.DataFrame(rows).to_csv(O / 'anchoring_mc_sensitivity.csv', index=False)
