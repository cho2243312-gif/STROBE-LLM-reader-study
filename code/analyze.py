from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

def load(name):
    return pd.read_csv(DATA / name, keep_default_na=False, dtype={'item': str})
models = load('model_ratings.csv')
development = load('development_ratings.csv')
readers = load('reader_ratings.csv')
ITEMS = '1a 1b 2 3 4 5 6a 6b 7 8 9 10 11 12a 12b 12c 12d 12e 13a 13b 13c 14a 14b 14c 15 16a 16b 16c 17 18 19 20 21 22'.split()
CL = ['Yes', 'No', 'NA']
SEED = 20261117
B = 2000
rng = np.random.default_rng(SEED)
descriptions = {}

def norm(v):
    s = str(v).strip().lower().replace('.', '')
    z = {'yes': 'Yes', 'no': 'No', 'na': 'NA', 'not applicable': 'NA', 'partial': 'No'}.get(s)
    if z is None:
        raise ValueError(f'Unknown status {v!r}')
    return z

def modal(v):
    c = Counter(v)
    s = c.most_common()
    return s[0][0] if len(s) == 1 or s[0][1] > s[1][1] else 'Indeterminate'

def entropy(v):
    return -sum((c / 5 * np.log2(c / 5) for c in Counter(v).values()))

def cms(df, pred, papers):
    arr = np.zeros((len(papers), 3, 4), int)
    idx = {p: i for (i, p) in enumerate(papers)}
    for (p, y, a) in zip(df.paper, df.ref, pred):
        arr[idx[p], CL.index(y), CL.index(a) if a in CL else 3] += 1
    return arr
MN = ['accuracy', 'balanced_accuracy', 'macro_f1', 'No_recall', 'No_precision', 'No_f1', 'Yes_sensitivity', 'Yes_specificity']

def met(c):
    c = np.asarray(c, float)
    tp = np.diagonal(c[..., :3], axis1=-2, axis2=-1)
    nr = c.sum(axis=-1)
    nc = c.sum(axis=-2)[..., :3]
    tot = c.sum(axis=(-1, -2))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack([tp.sum(axis=-1) / tot, np.mean(tp / nr, axis=-1), np.mean(2 * tp / (nr + nc), axis=-1), tp[..., 1] / nr[..., 1], tp[..., 1] / nc[..., 1], 2 * tp[..., 1] / (nr[..., 1] + nc[..., 1]), tp[..., 0] / nr[..., 0], (tot - nr[..., 0] - nc[..., 0] + tp[..., 0]) / (tot - nr[..., 0])], axis=-1)

def interval(v):
    return np.nanquantile(v, [0.025, 0.975]).tolist()

def pval(v):
    return min(1.0, 2 * (min(np.sum(v <= 0), np.sum(v >= 0)) + 1) / (len(v) + 1))
metrics = []
differences = []
confusions = []

def summarize(phase, name, df, pred, papers, counts):
    a = cms(df, pred, papers)
    point = met(a.sum(axis=0))
    boot = met(np.einsum('bi,ijk->bjk', counts, a))
    c = a.sum(axis=0)
    for (j, k) in enumerate(MN):
        metrics.append({'phase': phase, 'analysis': name, 'metric': k, 'estimate': point[j], 'ci_low': interval(boot[:, j])[0], 'ci_high': interval(boot[:, j])[1], 'observations': int(c.sum())})
    for (i, y) in enumerate(CL):
        for (j, p) in enumerate(CL + ['Indeterminate']):
            confusions.append({'phase': phase, 'analysis': name, 'reference': y, 'prediction': p, 'n': int(c[i, j])})
    return (point, boot)

def contrast(phase, name, a, b):
    dp = a[0] - b[0]
    db = a[1] - b[1]
    for (j, k) in enumerate(MN):
        differences.append({'phase': phase, 'comparison': name, 'metric': k, 'estimate': dp[j], 'ci_low': interval(db[:, j])[0], 'ci_high': interval(db[:, j])[1], 'p_two_sided': pval(db[:, j])})
ALL = {}
for ph in [1, 2, 3]:
    subset = models[models.phase == ph]
    records = {(r.model, r.paper, r.item, r.run): norm(r.status) for r in subset.itertuples()}
    assert len(records) == len(subset) and subset.groupby(['model', 'paper', 'run']).item.apply(lambda values: set(values) == set(ITEMS)).all()
    if ph < 3:
        g = development[development.phase == ph].copy()
        g['ref'] = g.ref.map(norm)
        papers = sorted(g.paper.unique())
        ct = rng.multinomial(len(papers), [1 / len(papers)] * len(papers), B)
        humans = []
        for (j, h) in enumerate(['reader1', 'reader2', 'reader3'], 1):
            t = g[['paper', 'item', 'ref', 'journal']].copy()
            t['reader'] = j
            t['response'] = g[h].map(norm).values
            humans.append(t)
            summarize(ph, f'Reader {j}', t, t.response, papers, ct)
        H = pd.concat(humans, ignore_index=True)
        summarize(ph, 'Pooled standalone readers', H, H.response, papers, ct)
        for model in ['GPT', 'Gemini', 'Claude']:
            t = g[['paper', 'item', 'ref', 'journal']].copy()
            vs = [[records[model, r.paper, r.item, z] for z in range(1, 6)] for r in t.itertuples()]
            t['run1'] = [v[0] for v in vs]
            t['modal'] = [modal(v) for v in vs]
            t['entropy'] = [entropy(v) for v in vs]
            t['route'] = t.entropy > 0.6
            summarize(ph, f'{model} run 1', t, t.run1, papers, ct)
            summarize(ph, f'{model} five-run modal', t, t.modal, papers, ct)
            hybrid = H.merge(t[['paper', 'item', 'modal', 'route']], on=['paper', 'item'], validate='many_to_one')
            hybrid['pred'] = np.where(hybrid.route, hybrid.response, hybrid.modal)
            summarize(ph, f'{model} simulated hybrid', hybrid, hybrid.pred, papers, ct)
            if model == 'Claude':
                ALL[ph] = t
                t.assign(error=t.modal != t.ref).to_csv(OUT / f'phase{ph}_claude_pairs.csv', index=False)
                for i in [1, 2, 3]:
                    a = hybrid[hybrid.reader == i]
                    summarize(ph, f'Claude simulated hybrid reader {i}', a, a.pred, papers, ct)
            descriptions[f'phase{ph}_{model}_routing'] = {'accepted': int(sum(~t.route)), 'routed': int(sum(t.route)), 'total': len(t), 'modal_ties': int(sum(t.modal == 'Indeterminate'))}
    else:
        P = readers[['paper', 'item', 'ref', 'journal']].drop_duplicates().copy()
        assert len(P) == 3400
        papers = sorted(P.paper.unique())
        ct = rng.multinomial(100, [0.01] * 100, B)
        vs = [[records['Claude', r.paper, r.item, z] for z in range(1, 6)] for r in P.itertuples()]
        P['run1'] = [v[0] for v in vs]
        P['modal'] = [modal(v) for v in vs]
        P['entropy'] = [entropy(v) for v in vs]
        P['route'] = P.entropy > 0.6
        R = readers.merge(P, on=['paper', 'item', 'ref', 'journal'], validate='many_to_one')
        R['correct'] = (R.ref == R.response).astype(int)
        R.to_csv(OUT / 'phase3_readers.csv', index=False)
        A = R[R['mode'] == 'AI-assisted']
        S = R[R['mode'] == 'Standalone']
        assert all(A[A.route == False].response == A[A.route == False].modal)
        BASE = {}
        for (name, df, pred) in [('Single-run', P, P.run1), ('Five-run modal', P, P.modal), ('AI-assisted', A, A.response), ('Standalone', S, S.response), ('Accepted subset', P[~P.route], P[~P.route].modal)]:
            BASE[name] = summarize(3, name, df, pred, papers, ct)
        contrast(3, 'AI-assisted minus standalone', BASE['AI-assisted'], BASE['Standalone'])
        contrast(3, 'Five-run minus single-run', BASE['Five-run modal'], BASE['Single-run'])
        contrast(3, 'AI-assisted minus five-run', BASE['AI-assisted'], BASE['Five-run modal'])
        for j in range(1, 5):
            results = []
            for m in ['AI-assisted', 'Standalone']:
                a = R[(R.reader == j) & (R['mode'] == m)]
                results.append(summarize(3, f'Reader {j} {m}', a, a.response, papers, ct))
            contrast(3, f'Reader {j} assisted minus standalone', *results)
        rank = ALL[1].assign(error=ALL[1].modal != ALL[1].ref).groupby('item').error.agg(['sum', 'count']).reset_index()
        rank['order'] = rank.item.map(ITEMS.index)
        rank = rank.sort_values(['sum', 'order'], ascending=[False, True])
        rank.to_csv(OUT / 'phase1_item_ranking.csv', index=False)
        top = rank.item.head(4).tolist()
        descriptions['top_four'] = top
        routes = []
        for (name, route) in [('Uncertainty only', S.route), ('Item only', S.item.isin(top)), ('Combined', S.route | S.item.isin(top))]:
            pred = np.where(route, S.response, S.modal)
            res = summarize(3, 'Counterfactual ' + name, S, pred, papers, ct)
            routes.append({'strategy': name, 'routed_fraction': float(route.mean()), 'nonrouted_tie_observations': int(sum(~route & (S.modal == 'Indeterminate')))})
            contrast(3, 'Counterfactual ' + name + ' minus five-run', res, BASE['Five-run modal'])
        pd.DataFrame(routes).to_csv(OUT / 'routing_workloads.csv', index=False)
        itemout = []
        for item in ITEMS:
            a = P[P.item == item]
            s = S[S.item == item]
            h = A[A.item == item]
            ac = a[~a.route]
            row = {'item': item, 'Yes': int(sum(a.ref == 'Yes')), 'No': int(sum(a.ref == 'No')), 'NA': int(sum(a.ref == 'NA')), 'modal_accuracy': float((a.ref == a.modal).mean()), 'accepted': len(ac), 'accepted_errors': int(sum(ac.ref != ac.modal)), 'standalone_accuracy': float((s.ref == s.response).mean()), 'assisted_accuracy': float((h.ref == h.response).mean()), 'routed': int(sum(a.route))}
            for y in CL:
                for z in CL + ['Indeterminate']:
                    row[y + '->' + z] = int(sum((a.ref == y) & (a.modal == z)))
            itemout.append(row)
        pd.DataFrame(itemout).to_csv(OUT / 'phase3_item_confusions.csv', index=False)
        anch = []
        for erroneous in [False, True]:
            data = []
            for mode in ['AI-assisted', 'Standalone']:
                a = R[(R['mode'] == mode) & R.route & (R.modal != 'Indeterminate')]
                a = a[a.modal != a.ref] if erroneous else a
                z = a.assign(same=(a.response == a.modal).astype(int)).groupby('paper').agg(num=('same', 'sum'), den=('same', 'size')).reindex(papers, fill_value=0)
                num = z.num.values
                den = z.den.values
                v = ct @ num / (ct @ den)
                point = num.sum() / den.sum()
                data.append((point, v))
                anch.append({'subset': 'incorrect suggestion' if erroneous else 'all unique suggestions', 'mode': mode, 'numerator': int(num.sum()), 'denominator': int(den.sum()), 'estimate': point, 'ci_low': interval(v)[0], 'ci_high': interval(v)[1]})
            v = data[0][1] - data[1][1]
            anch.append({'subset': 'incorrect suggestion' if erroneous else 'all unique suggestions', 'mode': 'difference', 'estimate': data[0][0] - data[1][0], 'ci_low': interval(v)[0], 'ci_high': interval(v)[1], 'p_two_sided': pval(v)})
        pd.DataFrame(anch).to_csv(OUT / 'anchoring.csv', index=False)
        P['error'] = (P.modal != P.ref).astype(int)
        P['within_entropy'] = P.entropy - P.groupby('item').entropy.transform('mean')
        P['between_entropy'] = P.groupby('item').entropy.transform('mean')
        P.to_csv(OUT / 'phase3_pairs.csv', index=False)
        levels = sorted(P.entropy.unique())
        lc = np.zeros((100, len(levels), 2), int)
        for (j, p) in enumerate(papers):
            a = P[P.paper == p]
            for (k, e) in enumerate(levels):
                z = a[np.isclose(a.entropy, e)]
                lc[j, k] = [len(z), z.error.sum()]

        def discrimin(c):
            n = c[..., 0]
            err = c[..., 1]
            non = n - err
            pos = err.sum(axis=-1)
            neg = non.sum(axis=-1)
            auc = (err * (np.cumsum(non, axis=-1) - non / 2)).sum(axis=-1) / (pos * neg)
            ne = n[..., ::-1]
            ee = err[..., ::-1]
            prec = np.cumsum(ee, axis=-1) / np.cumsum(ne, axis=-1)
            ap = (prec * ee / pos[..., None]).sum(axis=-1)
            return (auc, ap)
        point = discrimin(lc.sum(axis=0))
        boot = discrimin(np.einsum('bi,ijk->bjk', ct, lc))
        descriptions['error_discrimination'] = {k: {'estimate': float(point[j]), 'ci': interval(boot[j])} for (j, k) in enumerate(['AUROC', 'average_precision'])}
        descriptions['error_discrimination']['note'] = 'AUPRC implemented as non-interpolated average precision, not trapezoidal PR area.'
        pd.DataFrame([{'entropy_bits': float(e), 'coverage': float(np.mean(P.entropy <= e + 1e-09)), 'accepted_error_rate': float(P[P.entropy <= e + 1e-09].error.mean())} for e in levels]).to_csv(OUT / 'risk_coverage.csv', index=False)
rt = load('runtime_logs.csv')
rt['seconds'] = pd.to_numeric(rt.seconds, errors='coerce')
T = load('reader_times.csv')
assert len(T) == 400 and T.time_min.notna().all()
T.to_csv(OUT / 'reader_times.csv', index=False)
tim = []
for ((reader, mode), a) in T.groupby(['reader', 'mode']):
    tim.append({'sample': 'manual', 'reader': str(reader), 'mode': mode, 'n': len(a), 'mean': a.time_min.mean(), 'sd': a.time_min.std()})
for (mode, a) in T.groupby('mode'):
    tim.append({'sample': 'manual', 'reader': 'pooled', 'mode': mode, 'n': len(a), 'mean': a.time_min.mean(), 'sd': a.time_min.std()})
q = rt[rt.phase == 3].groupby('paper').seconds.agg(['count', 'max', 'sum'])
descriptions['missing_runtime'] = rt[(rt.phase == 3) & rt.seconds.isna()].to_dict('records')
q = q[q['count'] == 5]
times = T.merge(q, left_on='paper', right_index=True, validate='many_to_one')
base = times[times['mode'] == 'Standalone'].time_min.mean()
descriptions['complete_timing_manuscripts'] = len(q)
for (mode, a) in times.groupby('mode'):
    if mode == 'Standalone':
        tim.append({'sample': 'complete inference records', 'reader': 'pooled', 'mode': 'Standalone matched', 'n': len(a), 'mean': a.time_min.mean(), 'sd': a.time_min.std()})
    else:
        for typ in ['max', 'sum']:
            vals = a.time_min + a[typ] / 60
            tim.append({'sample': 'complete inference records', 'reader': 'pooled', 'mode': 'AI-assisted ' + ('parallel scenario' if typ == 'max' else 'sequential scenario'), 'n': len(a), 'mean': vals.mean(), 'sd': vals.std(), 'relative_reduction': 1 - vals.mean() / base})
pd.DataFrame(tim).to_csv(OUT / 'time_summary.csv', index=False)
papers = sorted(T.paper.unique())
ct = rng.multinomial(100, [0.01] * 100, B)
Tmeans = T.groupby(['paper', 'mode']).time_min.mean().unstack().reindex(papers)
db = ct @ (Tmeans['AI-assisted'] - Tmeans['Standalone']).values / 100
redu = 1 - ct @ Tmeans['AI-assisted'].values / (ct @ Tmeans['Standalone'].values)
descriptions['manual_time_difference'] = {'estimate': float((Tmeans['AI-assisted'] - Tmeans['Standalone']).mean()), 'ci': interval(db), 'p_two_sided': pval(db), 'relative_reduction': float(1 - Tmeans['AI-assisted'].mean() / Tmeans['Standalone'].mean()), 'reduction_ci': interval(redu)}
pd.DataFrame(metrics).to_csv(OUT / 'metrics_ci.csv', index=False)
pd.DataFrame(differences).to_csv(OUT / 'contrasts_ci.csv', index=False)
pd.DataFrame(confusions).to_csv(OUT / 'confusion_matrices.csv', index=False)
(OUT / 'analysis_settings.json').write_text(json.dumps({'seed': SEED, 'bootstrap_resamples': B, 'bootstrap_unit': 'manuscript; all items/readers sampled together', 'partial_policy': 'No', 'modal_tie': 'Indeterminate counted incorrect; routed under uncertainty/combined rules', 'item_only_nonrouted_tie': 'Indeterminate counted incorrect; does not add undeclared human workload', 'item_top4_tiebreak': 'canonical STROBE item order', 'noninferiority_margin': -0.02, 'timing': '100 manuscripts for manual; only complete five-run runtime records for inferred total', **descriptions}, indent=2))
print(json.dumps(descriptions, indent=2))
print('WROTE', OUT)
counts = []
for mode, observations in R.groupby('mode'):
    predicted = observations.response == 'No'
    reference = observations.ref == 'No'
    counts.append(dict(mode=mode, observations=len(observations), correct=observations.correct.sum(),
                       reference_no=reference.sum(), predicted_no=predicted.sum(),
                       true_positive=(reference & predicted).sum(), false_positive=(~reference & predicted).sum()))
pd.DataFrame(counts).to_csv(OUT / 'reader_counts.csv', index=False)

evidence = load('evidence_audit.csv')
audit_counts = []
for sample, group in evidence.groupby('sample'):
    agree = group.displayed == group.reference
    yes = group[group.displayed == 'Yes']
    verified = yes[yes.quote_found == 'Yes']
    for outcome, values in [
        ('Supported', group.support == 'Yes'),
        ('Supported among agreements', group.loc[agree, 'support'] == 'Yes'),
        ('Supported among disagreements', group.loc[~agree, 'support'] == 'Yes'),
        ('Quotation located among Yes judgments', yes.quote_found == 'Yes'),
        ('Correct page among located Yes quotations', verified.page_correct == 'Yes'),
    ]:
        audit_counts.append(dict(sample=sample, outcome=outcome, numerator=values.sum(), denominator=len(values)))
pd.DataFrame(audit_counts).to_csv(OUT / 'evidence_audit_counts.csv', index=False)
