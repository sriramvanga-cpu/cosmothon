"""Refresh the numbers in report/index.html from report/metrics.json and the run's JSON metadata.

The page keeps its prose; numbers that change between runs live in marked spans, blocks or
tables. This script replaces those, so a new run cannot silently leave the page quoting the
old model. Run it after train.py:

  .venv/bin/python report_page.py
"""
import html
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
REPORT, DATA = ROOT / "report", ROOT / "data"
PAGE = REPORT / "index.html"

NAMES = {"planet": "Planet transit", "eclipsing_binary": "Eclipsing binary",
         "delta_scuti": "δ Scuti", "gamma_dor": "γ Doradus", "rotation": "Spotted, rotating",
         "quiet": "Quiet", "hybrid": "δ Scuti / γ Dor hybrid"}
FEATURE_NAMES = {"ls_power_pmode": "δ Scuti pulsation power", "ls_power_gmode": "γ Doradus pulsation power",
                 "smoothness": "smoothness", "bls_log_depth": "dip depth", "bls_log_period": "dip period",
                 "ls_log_period": "periodogram period", "log_rms": "scatter", "bls_duty_cycle": "duty cycle",
                 "bls_period_repeats": "whether the dip period repeats",
                 "ls_period_repeats": "whether the periodogram period repeats",
                 "ingress_frac": "ingress fraction", "bls_snr": "dip signal-to-noise",
                 "frac_above_3sig": "share of points above 3σ", "frac_below_3sig": "share of points below 3σ",
                 "skew": "skewness", "kurtosis": "kurtosis"}
CLASS_ORDER = ["planet", "eclipsing_binary", "delta_scuti", "gamma_dor", "rotation", "quiet", "hybrid"]


def esc(value):
    return html.escape(str(value), quote=True)


def pct(value, digits=1):
    return f"{100 * float(value):.{digits}f}%"


def comma(value):
    return f"{int(value):,}"


def block(page, name, content):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(page):
        raise SystemExit(f"report/index.html is missing the {name} markers")
    return pattern.sub(lambda _: start + content + end, page)


def js_block(page, name, content):
    start, end = f"// {name}:start", f"// {name}:end"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(page):
        raise SystemExit(f"report/index.html is missing the {name} markers")
    return pattern.sub(lambda _: start + "\n  " + content + "\n  " + end, page)


def metric(page, key, value):
    pattern = re.compile(r'(<span data-metric="' + re.escape(key) + r'">).*?(</span>)', re.S)
    if not pattern.search(page):
        raise SystemExit(f"report/index.html is missing the {key} span")
    return pattern.sub(lambda m: m.group(1) + esc(value) + m.group(2), page)


def count(page, key, value):
    pattern = re.compile(r'(<td class="n" data-count="' + re.escape(key) + r'">).*?(</td>)', re.S)
    if not pattern.search(page):
        raise SystemExit(f"report/index.html is missing the {key} count cell")
    return pattern.sub(lambda m: m.group(1) + esc(value) + m.group(2), page)


def quiet_rotation_disagreements():
    """Symmetric 'either Santos+ catalog disagrees' count on the sampled quiet/rotation labels."""
    cat = DATA / "catalogs"

    def kics(name, period_col=None, max_period=None):
        d = pd.read_csv(cat / name)
        if period_col:
            d = d[d[period_col] < max_period]
        return set(d.KIC.astype(int))

    s19_rot = kics("J_ApJS_244_21_table3_KIC_Prot_Sph.csv", "Prot", 30)
    s19_quiet = kics("J_ApJS_244_21_table4_KIC.csv")
    s21_rot = kics("J_ApJS_255_17_table1_KIC_Prot_Sph.csv", "Prot", 30)
    s21_quiet = kics("J_ApJS_255_17_table2_KIC.csv")
    labels = pd.read_csv(DATA / "labels.csv").drop_duplicates("kic")
    n = 0
    for row in labels[labels.label.isin(["quiet", "rotation"])].itertuples():
        if row.label == "quiet" and (row.kic in s19_rot or row.kic in s21_rot):
            n += 1
        elif row.label == "rotation" and (row.kic in s19_quiet or row.kic in s21_quiet):
            n += 1
    return n


def cleaning_figure():
    path = REPORT / "cleaning.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    kic, quarter = int(meta["kic"]), int(meta["quarter"])
    files = list((DATA / "lcq").glob(f"{kic}_*.npz"))
    amp = depth = None
    for f in files:
        with np.load(f) as d:
            if int(d["quarter"]) != quarter:
                continue
        import features as F
        t, flux, flat = F.clean(f)
        amp = float(np.percentile(np.abs(flux), 99.5) * 100)
        break
    depth = float(meta["depth_ppt"]) / 10  # ppt -> percent
    period = float(meta["period"])
    koi = pd.read_csv(DATA / "koi.csv")
    host = koi[koi.kepid == kic].copy()
    name = None
    if len(host):
        host = host.assign(match=[min(abs(period / p - k) for k in (0.5, 1, 2)) for p in host.koi_period])
        best = host.sort_values("match").iloc[0]
        if best.match < 0.01 and isinstance(best.kepler_name, str):
            name = best.kepler_name
    planet = f"its planet {name}" if name else "its planet"
    amp_text = f"{amp:.1f}" if amp is not None else "a few"
    alt = (f"Four stacked panels for KIC {kic} in Quarter {quarter}. Raw flux swings by about {amp_text} percent "
           f"from starspots; the normalized curve keeps that swing with a smooth trend line through it; the "
           f"flattened curve is flat noise with small dips; folded at {period:.4f} days it shows a transit dip "
           f"about {depth:.2f} percent deep.")
    caption = (f"<figcaption><b>Plate 1. One spotted star through each step.</b> Starspots move KIC {kic}'s "
               f"brightness by about {amp_text}%. The transit of {planet}, about {depth:.3g}% deep every "
               f"{period:.2f} days, appears only once the spots are flattened out and the curve is folded at "
               f"the period the search found.</figcaption>")
    return alt, caption


def main():
    page = PAGE.read_text()
    m = json.loads((REPORT / "metrics.json").read_text())
    per = m["per_class"]
    labels = m["test_confusion"]["labels"]
    cm = np.array(m["test_confusion"]["matrix"])
    n_test = int(m["n_test"])
    n_correct = int(np.trace(cm))
    n_stars = m["n_stars"]
    n_all = sum(int(v) for v in n_stars.values())
    n_known = n_all - int(n_stars.get("candidate", 0))
    n_quarter_files = sum(int(v) for v in m["n_quarters"].values())
    n_labeled_quarters = int(m["n_train_quarters"]) + int(m["n_test_quarters"])
    n_features = int(m.get("n_features", 0))
    model = joblib.load(m.get("model_file", DATA / "model.joblib"))
    n_iter = int(getattr(model, "n_iter_", 0))
    scores = m["test_scores"]
    one = m["test_scores_one_quarter"]
    cv_acc, cv_std = m.get("cv5_accuracy", [None, None])
    cv_bal = m.get("ablation_cv5", {}).get("all_features", {}).get("cv_balanced_accuracy")
    rank = {c: i for i, c in enumerate(labels)}

    # Header stats
    stats = [
        (pct(m["test_accuracy"]), f"of {comma(n_test)} held-out stars classified correctly ({comma(n_correct)})"),
        (pct(scores["balanced_accuracy"]),
         f"balanced accuracy, every class counted equally; {pct(cv_bal)} in five-fold cross-validation"
         if cv_bal is not None else "balanced accuracy, every class counted equally"),
        (pct(per["planet"]["recall"]),
         f"of held-out planets caught; {pct(per['planet']['precision'])} of “planet” calls were right"),
    ]
    cand = pd.read_csv(REPORT / "candidates.csv")
    match = cand.period_match.astype(str).str.lower().isin(["true", "1"])
    n_cand_planet = int((cand.pred == "planet").sum())
    n_match = int(((cand.pred == "planet") & match).sum())
    stats.append((f"{n_cand_planet} of {len(cand)}",
                  f"unconfirmed candidates called planets, {n_match} at their catalog period"))
    stats_html = "\n    ".join(
        f'<div class="stat"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in stats)
    page = block(page, "stats", "\n    " + stats_html + "\n    ")

    # Inline numbers
    page = metric(page, "acc_round", f"{100 * m['test_accuracy']:.0f}")
    page = metric(page, "acc_pct", pct(m["test_accuracy"]))
    page = metric(page, "n_test", comma(n_test))
    page = metric(page, "n_known", comma(n_known))
    page = metric(page, "n_quarter_files", comma(n_quarter_files))
    page = metric(page, "quarters_per_star", f"{n_quarter_files / n_all:.1f}")
    page = metric(page, "n_features", n_features)
    page = metric(page, "n_labeled_quarters", comma(n_labeled_quarters))
    page = metric(page, "n_iter", n_iter)
    page = metric(page, "one_bal", pct(one["balanced_accuracy"]))
    page = metric(page, "run_date", datetime.fromisoformat(m["environment"]["generated"]).strftime("%d %B %Y").lstrip("0"))
    for c in CLASS_ORDER:
        if c in n_stars:
            page = count(page, c, comma(n_stars[c]))
    if "candidate" in n_stars:
        page = count(page, "candidate", comma(n_stars["candidate"]))

    # Results lead
    planet_like = m.get("test_planet_like_binaries", 0)
    if cv_acc is not None:
        cv_part = (f"Five-fold cross-validation over all {comma(n_known)} labeled stars gives {pct(cv_acc)} ± "
                   f"{100 * cv_std:.1f}%" + (f" ({pct(cv_bal)} balanced)" if cv_bal is not None else "") +
                   ", so the held-out score is not a lucky split. ")
    else:
        cv_part = ""
    conf90 = next((r for r in m.get("test_confidence", []) if r["threshold"] == 0.9), None)
    conf_part = (f" At a 0.9 confidence threshold it answers {pct(conf90['coverage'])} of stars at "
                 f"{pct(conf90['accuracy'])} accuracy." if conf90 else "")
    lead = (
        f"A quarter of the stars ({comma(n_test)}) were set aside before training, in the same class proportions, "
        f"with every one of their quarters: no quarter of a test star was seen during training. Weighing every "
        f"class equally, balanced accuracy is {pct(scores['balanced_accuracy'])}. {cv_part}Seen in a single quarter, "
        f"the same test stars are still {pct(one['accuracy'])} right. Of the {comma(planet_like)} test stars that "
        f"Kepler once flagged as planet candidates and later showed to be binaries, "
        f"{pct(scores['planet_like_binary_recall'])} are called binaries. For "
        f"{pct(m['test_planets_period_recovered'])} of held-out planets, the transit search found the published "
        f"orbital period on its own (within 1%, or at twice or half the period).{conf_part}"
    )
    page = block(page, "results-lead", f"<p>{esc(lead)}</p>")

    # Per-class table
    rows = []
    for c in CLASS_ORDER:
        if c not in per:
            continue
        n = int(cm[rank[c]].sum()) if c in rank else 0
        rows.append(f'<tr><td>{esc(NAMES.get(c, c))}</td><td class="n">{per[c]["precision"]:.2f}</td>'
                    f'<td class="n">{per[c]["recall"]:.2f}</td><td class="n">{per[c]["f1-score"]:.2f}</td>'
                    f'<td class="n">{comma(n)}</td></tr>')
    page = block(page, "perclass", "\n          " + "\n          ".join(rows) + "\n          ")

    # Error list
    def cell(a, b):
        return int(cm[rank[a], rank[b]]) if a in rank and b in rank else 0

    qr = quiet_rotation_disagreements()
    qr_test = m.get("test_quiet_rotation") or {}
    agreed = qr_test.get("agreed", {}).get("recall", {}).get("quiet")
    disputed = qr_test.get("disputed", {}).get("recall", {}).get("quiet")
    swaps_qr = cell("quiet", "rotation") + cell("rotation", "quiet")
    swaps_dg = cell("delta_scuti", "gamma_dor") + cell("gamma_dor", "delta_scuti")
    p2e, e2p = cell("planet", "eclipsing_binary"), cell("eclipsing_binary", "planet")
    qr_caption = (f" On held-out stars both catalogs agree on, quiet recall is {pct(agreed)}; on the disputed "
                  f"ones it is {pct(disputed)}." if agreed is not None and disputed is not None else "")
    errors = f"""
      <ul>
        <li><b>{swaps_qr} swaps between quiet and spotted.</b> Partly the catalogs' own boundary: for {comma(qr)} of our quiet and spotted stars, the more sensitive Santos+ 2019/2021 catalogs disagree with the McQuillan+ label we train on.{qr_caption}</li>
        <li><b>{cell('eclipsing_binary', 'quiet')} binaries called quiet.</b> Their eclipses are usually very shallow in our data, likely diluted by a brighter neighbour, and the search finds them in only about one quarter in five.</li>
        <li><b>{swaps_dg} swaps between δ Scuti and γ Doradus.</b> Many such stars pulsate both ways at once, so the catalog label is partly a choice.</li>
        <li><b>{p2e + e2p} planet–binary mix-ups</b> among {comma(int(cm[rank['planet']].sum() + cm[rank['eclipsing_binary']].sum()))} planets and binaries: {e2p} binaries called planets, {p2e} planets called binaries.</li>
      </ul>"""
    page = block(page, "errors", errors)

    # Confusion alt text: diagonal plus the three largest off-diagonal cells
    off = [(int(cm[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j]
    off.sort(reverse=True)
    diag = ", ".join(f"{NAMES.get(labels[i], labels[i]).lower()} {int(cm[i, i])}" for i in range(len(labels)))
    worst = "; ".join(f"{n} {NAMES.get(a, a).lower()} predicted {NAMES.get(b, b).lower()}" for n, a, b in off[:3])
    page = block(page, "confusion-img",
                 f'<img src="confusion.png" alt="Confusion matrix of {comma(n_test)} held-out stars. Diagonal: '
                 f'{esc(diag)}. Largest off-diagonal: {esc(worst)}." loading="lazy">')

    # Learning curve finding, alt text and caption
    lc = m.get("learning_curve")
    if lc:
        big = max(r["stars_per_class"] for r in lc)
        end = {r["train_quarters"]: r for r in lc if r["stars_per_class"] == big}
        one_bal, all_bal = end["one"]["balanced_accuracy"], end["all"]["balanced_accuracy"]
        one_sw, all_sw = end["one"]["planet_binary_swaps"], end["all"]["planet_binary_swaps"]
        ablation = m.get("ablation_cv5", {})
        worth = (ablation.get("all_features", {}).get("cv_balanced_accuracy", 0)
                 - ablation.get("without_period_repeats", {}).get("cv_balanced_accuracy", 0))
        finding = (
            f"<p><b>What every quarter bought.</b> Training on all of each star's quarters instead of one raises "
            f"held-out balanced accuracy from {pct(one_bal)} to {pct(all_bal)} (Plate 4), and the “does it come "
            f"back” features, which need several quarters, are worth {100 * worth:.1f} points on their own. They "
            f"also taught us a trap: a model given those features first fell to 81.5% on stars seen only once, "
            f"because it had almost never trained on a star without them. Blanking them on part of the training "
            f"samples fixed it.</p>")
        page = block(page, "finding", finding)
        alt = (f"Two line charts against training stars per class. Left, held-out balanced accuracy: training on "
               f"every quarter ends at {pct(all_bal)}, training on one quarter per star at {pct(one_bal)}. Right, "
               f"held-out planet–binary mix-ups end at {all_sw} and {one_sw}.")
        page = block(page, "learning-img", f'<img src="learning.png" alt="{esc(alt)}" loading="lazy">')
        caption = (f"<figcaption><b>Plate 4. More stars, and more quarters per star.</b> The same {comma(n_test)} "
                   f"held-out stars, every quarter voting; the lines differ only in how many quarters of each "
                   f"training star the model saw. More stars cut planet–binary mix-ups most; more quarters lift "
                   f"accuracy most.</figcaption>")
        page = block(page, "learning-caption", caption)

    # Feature importance
    ipath = REPORT / "importance.json"
    if ipath.exists():
        imp = json.loads(ipath.read_text())
        top, rest, tail = imp[0], imp[1:5], imp[-3:]
        follow = [FEATURE_NAMES.get(r["feature"], r["feature"].replace("_", " ")) for r in rest]
        follow_txt = ", ".join(follow[:-1]) + (" and " + follow[-1] if len(follow) > 1 else follow[0] if follow else "")
        low = ", ".join(FEATURE_NAMES.get(r["feature"], r["feature"].replace("_", " ")) for r in tail)
        alt = (f"Horizontal bar chart of feature importance. By far the largest: "
               f"{FEATURE_NAMES.get(top['feature'], top['feature'].replace('_', ' '))}, then {follow_txt}. "
               f"Smallest: {low}.")
        page = block(page, "importance-img", f'<img src="importance.png" alt="{esc(alt)}" loading="lazy">')
        caption = (f"<figcaption><b>Plate 2.</b> Shuffling the strongest feature, "
                   f"{esc(FEATURE_NAMES.get(top['feature'], top['feature'].replace('_', ' ')))}, alone costs "
                   f"{100 * float(top['drop']):.0f} points of balanced accuracy; {esc(follow_txt)} follow.</figcaption>")
        page = block(page, "importance-caption", caption)

    # Classes gallery
    cpath = REPORT / "classes.json"
    if cpath.exists():
        rows = json.loads(cpath.read_text())
        labels_txt = ", ".join(NAMES.get(r["label"], r["label"]).lower() for r in rows)
        alt = (f"Six rows, one per class ({esc(labels_txt)}), each with 20 days of brightness and the curve folded "
               f"at its period: a small planet dip, a deep binary eclipse, fast delta Scuti pulsation, beating "
               f"gamma Doradus pulsation, a slow starspot wave and flat noise.")
        page = block(page, "classes-img", f'<img src="classes.png" alt="{esc(alt)}" loading="lazy">')
        caption = (f"<figcaption><b>Plate 5.</b> Left, 20 days of brightness from one quarter; right, that "
                   f"quarter folded at its period (the transit search's for dips, the periodogram's for variables), "
                   f"with the median in black. Each is among the model's most confident correct calls in its "
                   f"class.</figcaption>")
        page = block(page, "classes-caption", caption)

    # Mistakes
    mpath = REPORT / "mistakes.json"
    if mpath.exists():
        rows = json.loads(mpath.read_text())
        bits = [f"{NAMES.get(r['label'], r['label']).lower()} called {NAMES.get(r['pred'], r['pred']).lower()}"
                for r in rows]
        alt = f"Four misclassified stars: {', '.join(bits)}." if len(rows) == 4 else f"Misclassified stars: {', '.join(bits)}."
        page = block(page, "mistakes-img", f'<img src="mistakes.png" alt="{esc(alt)}" loading="lazy">')
        notes = {
            ("gamma_dor", "delta_scuti"): "Slow pulsation with fast jitter on top; stars that pulsate both ways at once are the hardest pairs to label.",
            ("delta_scuti", "gamma_dor"): "Both pulsation classes sit close together; the catalog boundary is partly a choice.",
            ("delta_scuti", "eclipsing_binary"): "Folded at the transit-search period it can look like a close binary; this may be a binary with a pulsating member, or a label error.",
            ("eclipsing_binary", "delta_scuti"): "A pulsating member can hide the eclipse; this may be a label error.",
            ("rotation", "quiet"): "Shallow spot modulation can fall below the catalog's detection threshold.",
            ("quiet", "rotation"): "A weak spot signal can be real but below the catalog's threshold.",
            ("planet", "eclipsing_binary"): "A shallow eclipse can mimic a planet; the catalog and the light curve disagree.",
            ("eclipsing_binary", "planet"): "A grazing or diluted eclipse can look flat-bottomed, like a planet.",
        }
        grouped = defaultdict(list)
        for r in rows:
            grouped[(r["label"], r["pred"])].append(r)
        items = []
        for (true, pred), group in grouped.items():
            kics = ", ".join(f"KIC {r['kic']}" for r in group)
            items.append(f"<li><b>{esc(kics)}: {esc(NAMES.get(true, true))} called {esc(NAMES.get(pred, pred))}.</b> "
                         f"{esc(notes.get((true, pred), 'Catalog label versus the model call.'))}</li>")
        page = block(page, "mistakes-list", "\n  " + "\n  ".join(items) + "\n  ")

    # Candidates
    n_planet = int((cand.pred == "planet").sum())
    n_eb = int((cand.pred == "eclipsing_binary").sum())
    n_match = int(((cand.pred == "planet") & match).sum())
    n_uncertain = int(m.get("n_uncertain_candidates", cand.get("uncertain", pd.Series(False, index=cand.index)).sum()))
    top = cand.sort_values("p_planet", ascending=False).iloc[0]
    low = cand.sort_values("p_planet").iloc[0]
    cand_lead = (
        f"{len(cand)} Kepler Objects of Interest still listed as candidates. The model calls {n_planet} of them "
        f"planets, and for {n_match} of those the transit search landed on the catalog period by itself. It calls "
        f"{n_eb} eclipsing binaries. The most planet-like is {top.koi} (P(planet)={top.p_planet:.2f}, "
        f"{top.bls_period:.3f} d); the least is {low.koi} (P(planet)={low.p_planet:.2f}, {low.bls_period:.3f} d). "
        f"{n_uncertain} of the {len(cand)} calls are flagged uncertain (confidence < 0.6 or top-two margin < 0.2). "
        f"These are rankings for follow-up, not confirmations."
    )
    page = block(page, "cand-lead", f"<p>{esc(cand_lead)}</p>")
    chosen = pd.concat([cand.sort_values("p_planet", ascending=False).head(3),
                        cand.sort_values("p_planet").head(2)])
    cand_bits = ", ".join(f"{r.koi} predicted {NAMES.get(r.pred, r.pred).lower()} at P(planet)={r.p_planet:.2f}"
                          for r in chosen.itertuples())
    page = block(page, "candidates-img",
                 f'<img src="candidates.png" alt="Five candidate stars: {esc(cand_bits)}." loading="lazy">')
    cjs = pd.concat([cand.sort_values("p_planet", ascending=False).head(8),
                     cand.sort_values("p_planet").head(4)])
    entries = []
    for r in cjs.itertuples():
        entries.append(f"['{r.koi}',{int(r.kic)},'{r.pred}',{r.p_planet:.2f},{r.catalog_period:.3f},{r.bls_period:.3f}]")
    page = js_block(page, "cand-js", "const CAND = [" + ",".join(entries) + "];")

    # Famous stars: filled by experiments/famous_stars.py when available
    fpath = REPORT / "famous.json"
    if fpath.exists():
        famous = json.loads(fpath.read_text())
        items = []
        for r in famous:
            if r["kic"] == 11904151:
                items.append(f"<li><b>Kepler-10 (KIC 11904151)</b>, host of Kepler's first rocky planet. Over "
                             f"{r['n_quarters']} quarters the search finds {r['period']:.4f} days (published: "
                             f"0.8375) and the model says planet with p={r['p_planet']:.2f}. Seen in one quarter, "
                             f"the first version only leaned planet, 41% against 35% binary.</li>")
            else:
                items.append(f"<li><b>Boyajian's star (KIC 8462852).</b> With all {r['n_quarters']} quarters the "
                             f"model sees its famous deep, irregular dips, and having no class for them it picks the "
                             f"nearest, {esc(NAMES.get(r['pred'], r['pred']).lower())}, at only "
                             f"{r['p_pred']:.0%}. Wrong, but the low confidence says so.</li>")
        page = block(page, "famous", "\n    " + "\n    ".join(items) + "\n    ")

    # Cleaning figure
    cleaning = cleaning_figure()
    if cleaning:
        alt, caption = cleaning
        page = block(page, "cleaning-img", f'<img src="cleaning.png" alt="{esc(alt)}" loading="lazy">')
        page = block(page, "cleaning-caption", caption)

    PAGE.write_text(page)
    print(f"updated {PAGE}")


if __name__ == "__main__":
    main()
