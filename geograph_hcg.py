# %% [markdown]
# # GeoGraph-HCG: Heterogeneous Graph Learning for Actor–Conflict Event Link Prediction
#
# End-to-end code for the paper *"GeoGraph-HCG: A Heterogeneous Graph Learning Framework for Historical
# Conflict Dynamics and Actor–Event Relationship Modeling"*.
#
# **How to run (Kaggle):** attach the Correlates of War (COW) inter-, intra- and extra-state war datasets,
# turn on GPU and Internet, then *Run All*. All outputs (CSV tables and figures) are written to `/kaggle/working`.
# Set `FAST = True` in the configuration cell for a quick smoke test.
#
# | Section | Content | Paper |
# |---|---|---|
# | 1 | Graph construction from raw COW records | Sec. 3.2–3.4, Tables 2–9 |
# | 2 | Splits, training-only message-passing graph, random + hard negatives | Sec. 3.7–3.8 |
# | 3 | Models (GeoGraph-HCG, ablations, graph / tabular / heuristic baselines) | Sec. 3.5–3.6 |
# | 4 | Metrics | Sec. 3.8 |
# | 5–6 | Main benchmark: 20 random + 20 temporal splits | Tables 14–15, Fig. 2 |
# | 7 | HAN and RE-GCN-style baselines | Tables 14–15 |
# | 8 | Significance, Friedman/Nemenyi ranks, TOST equivalence | Table 16, Sec. 4.3 |
# | 9 | Ablations | Table 17, Fig. 3 |
# | 10 | Error analysis | Table 20, Fig. 5b |
# | 11 | Negative-sampling sensitivity | Table 18 |
# | 12 | Variants and validation-fitted score combination | Sec. 4.8 |
# | 13 | Cost, data efficiency, calibration | Table 19, Fig. 5a |
# | 14 | Figures | Figs. 2–6 |

# %%
!pip install -q torch_geometric xgboost

# %%
import os, time, random, warnings, json
from collections import defaultdict
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from torch_geometric.nn import RGCNConv, GCNConv, SAGEConv, HeteroConv, HGTConv
warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FAST = False          # True = quick smoke test
CFG = dict(N_SPLITS=20, EPOCHS=200, EVAL_EVERY=5, PATIENCE=8, H=64, LR=1e-3, WD=1e-5,
           SUP_FRAC=0.2, HARD_WINDOW=10, POOL=8, DROPOUT=0.2)
# number of splits used by the secondary analyses (as in the paper)
CFG.update(N_ANALYSIS=10, N_SENS=5, N_DE=5, N_CAL=10)
if FAST: CFG.update(N_SPLITS=3, EPOCHS=60, PATIENCE=4, N_ANALYSIS=2, N_SENS=2, N_DE=2, N_CAL=2)
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "./outputs"
os.makedirs(OUT, exist_ok=True)
SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print(DEVICE, CFG)

# %% [markdown]
# ## 1. Data: build the graph from the raw COW war files
# Attach the Kaggle dataset(s) holding the three COW war tables (inter-, intra-, extra-state). Actors, events and the
# three relation types are built here (539 actors / 592 events / 1,468 participation / 736 rivalry / 32 recurrence).
# If a file is missing and Internet is ON, the official COW CSVs are downloaded as a fallback.

# %%
import re, glob, io

def _norm(c): return re.sub(r"[^a-z0-9]", "", str(c).lower())
# official-COW and Kaggle snake_case column names -> internal names
ALIAS = {"warnum": "war_id", "warid": "war_id", "warname": "war_name", "wartype": "war_type",
         "ccode": "state_code", "statecode": "state_code", "statename": "state_name", "side": "side",
         "startyear1": "start_year1", "startyr1": "start_year1", "endyear1": "end_year1", "endyr1": "end_year1",
         "sidea": "side1_name", "sideb": "side2_name", "side1name": "side1_name", "side2name": "side2_name",
         "previouswar": "previous_war", "nextwar": "next_war", "outcome": "outcome",
         "combatfatalities": "combat_fatalities", "batdeath": "combat_fatalities", "batdeaths": "combat_fatalities",
         "side1fatalities": "side1_fatalities", "side2fatalities": "side2_fatalities",
         "sideadeaths": "side1_fatalities", "sidebdeaths": "side2_fatalities",
         "statefatalities": "state_fatalities", "nonstatefatalities": "nonstate_fatalities",
         "statedeaths": "state_fatalities", "nonstatedeaths": "nonstate_fatalities"}
def canon_cols(df):
    out, seen = {}, set()
    for c in df.columns:
        k = ALIAS.get(_norm(c), None)
        if k and k not in seen: out[c] = k; seen.add(k)
    return df.rename(columns=out)

def classify(df, fname):
    f = fname.lower().replace("-", "").replace("_", "")
    if "extra" in f: return "extrastate"
    if "intra" in f: return "intrastate"
    if "inter" in f: return "interstate"
    cols = set(df.columns)
    if "state_name" in cols and "side" in cols: return "interstate"
    if {"side1_name", "side2_name"} <= cols:
        return "extrastate" if ({"state_fatalities", "nonstate_fatalities"} & cols) else "intrastate"
    return None

OFFICIAL = {"interstate": "https://correlatesofwar.org/wp-content/uploads/Inter-StateWarData_v4.0.csv",
            "intrastate": "https://correlatesofwar.org/wp-content/uploads/Intra-StateWarData_v4.1.csv",
            "extrastate": "https://correlatesofwar.org/wp-content/uploads/Extra-StateWarData_v4.0.csv"}
def read_csv_any(p):
    for enc in ("utf-8", "latin-1"):
        try: return pd.read_csv(p, encoding=enc)
        except Exception: pass
    raise IOError(p)

RAW = {}
roots = [r for r in ["/kaggle/input", os.environ.get("RAW_DIR", ""), ".", "raw_data"] if r and os.path.exists(r)]
for root in roots:
    for p in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
        try: d = canon_cols(read_csv_any(p))
        except Exception: continue
        kind = classify(d, os.path.basename(p))
        if kind and "war_id" in d.columns and kind not in RAW:
            RAW[kind] = d; print(f"{kind:10s} <- {p}  {d.shape}")
for kind in OFFICIAL:
    if kind not in RAW:
        try:
            import requests
            r = requests.get(OFFICIAL[kind], timeout=60); r.raise_for_status()
            RAW[kind] = canon_cols(pd.read_csv(io.StringIO(r.content.decode("latin-1"))))
            print(f"{kind:10s} <- downloaded {OFFICIAL[kind]}  {RAW[kind].shape}")
        except Exception as ex:
            print(f"!! {kind}: not found and download failed ({type(ex).__name__}). Attach a Kaggle dataset with this file.")
assert len(RAW) == 3, "need inter-, intra- and extra-state war tables"

# %%
# ---- harmonize the three COW tables into one event catalogue, one actor list and three relation types
MISS = [-8, -9]
clean = {k: v.replace(MISS, np.nan) for k, v in RAW.items()}
master = pd.concat([d.groupby(["war_id", "war_name", "war_type"], as_index=False).first() for d in clean.values()],
                   ignore_index=True, sort=False)
for c in ["combat_fatalities", "side1_fatalities", "side2_fatalities", "state_fatalities", "nonstate_fatalities",
          "previous_war", "outcome"]:
    if c not in master.columns: master[c] = np.nan
ev = master.groupby("war_id").first().reset_index()
ev["start_year"] = ev["start_year1"]; ev["end_year"] = ev["end_year1"].fillna(ev["start_year1"])
ev["duration_years"] = (ev["end_year"] - ev["start_year"]).clip(lower=0)
ev["fatalities"] = sum(ev[c].fillna(0) for c in ["combat_fatalities", "side1_fatalities", "side2_fatalities",
                                                  "state_fatalities", "nonstate_fatalities"])
ev["era"] = (ev["start_year"] // 10) * 10
ev["event_id"] = range(len(ev))
events = ev[["event_id", "war_id", "war_name", "war_type", "start_year", "end_year", "duration_years", "fatalities",
             "outcome", "era"]].copy()
# COW codes -7 as "ongoing at the end of the data"; treat it as 2007 (not as a year)
_ong = events.end_year < 0
events.loc[_ong, "end_year"] = 2007
events["duration_years"] = (events.end_year - events.start_year).clip(lower=0)
WAR2EV = dict(zip(events.war_id.astype(int), events.event_id))

# actor mentions (raw names, original order) -> canonical actors
mentions = [(r.state_name, int(r.war_id)) for r in RAW["interstate"].itertuples() if pd.notna(r.state_name)]
for k in ("intrastate", "extrastate"):
    for r in RAW[k].itertuples():
        for v in (r.side1_name, r.side2_name):
            if pd.notna(v) and v not in MISS and v not in ("-8", "-9"): mentions.append((v, int(r.war_id)))
mentions = pd.DataFrame(mentions, columns=["raw_actor", "war_id"])
ACTOR_ALIASES = {"united states of america": "United States", "united states": "United States", "ussr": "Soviet Union",
                 "democratic republic of the congo": "Democratic Republic of Congo", "drc": "Democratic Republic of Congo",
                 "vietnam democratic rep": "North Vietnam", "republic of korea": "South Korea"}
norm_name = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).strip().lower()))
def to_canon(raw): return ACTOR_ALIASES.get(norm_name(raw), raw)
def actor_type_of(a):
    a = a.lower()
    if a in ("vietnam, republic of", "vietnam, democratic rep."): return "state"
    if a in ("opm, west papua", "opr, west papua"): return "non_state"
    if any(k in a for k in ["&", ",", " and ", "allies", "coalition", " et al"]): return "coalition"
    if any(k in a for k in ["rebel", "army", "forces", "liberal", "socialist", "communist", "nationalist", "front", "movement",
                            "party", "guerrilla", "taliban", "al qaeda", "militia", "war lord", "warlord", "sect", "tribe"]):
        return "non_state"
    return "state"
raw_unique = mentions.raw_actor.drop_duplicates().tolist()
amap = pd.DataFrame({"raw_actor": raw_unique}); amap["canonical_actor"] = amap.raw_actor.map(to_canon)
amap["actor_type"] = amap.canonical_actor.map(actor_type_of)
actors = amap[["canonical_actor", "actor_type"]].drop_duplicates().reset_index(drop=True)
actors["actor_id"] = range(len(actors)); actors = actors[["actor_id", "canonical_actor", "actor_type"]]
A_ID = dict(zip(actors.canonical_actor, actors.actor_id))
R2C = dict(zip(amap.raw_actor, amap.canonical_actor))

# participation
pe = mentions.assign(a=mentions.raw_actor.map(R2C).map(A_ID), e=mentions.war_id.map(WAR2EV)).dropna(subset=["a", "e"])
PART = pe[["a", "e"]].drop_duplicates().values.astype(int)

# rivalry (opposing sides of the same war). Names are looked up as recorded in COW
# (RIV_RESOLVE_ALIASES=True would also resolve aliased names).
RIV_RESOLVE_ALIASES = False
rv = (lambda s: A_ID.get(to_canon(s) if RIV_RESOLVE_ALIASES else s))
pairs = []
for _, g in RAW["interstate"].groupby("war_id"):
    s1 = g[g.side == 1].state_name.tolist(); s2 = g[g.side == 2].state_name.tolist()
    pairs += [(rv(a), rv(b)) for a in s1 for b in s2]
for k in ("intrastate", "extrastate"):
    pairs += [(rv(r.side1_name), rv(r.side2_name)) for r in RAW[k].itertuples() if pd.notna(r.side1_name) and pd.notna(r.side2_name)]
pairs = [(a, b) for a, b in pairs if a is not None and b is not None and a != b]   # drop self-loops
RIV = np.unique(np.sort(np.array(pairs, dtype=int), axis=1), axis=0) if pairs else np.zeros((0, 2), int)

# recurrence: previous_war -> current war
rec, multi = [], 0
EXPAND_MULTI = False   # False = skip multi-war entries such as "404, 410"
def _ids(v):
    try: return [int(float(v))]
    except Exception:
        global multi; multi += 1
        return [int(t) for t in re.findall(r"\d+", str(v))] if EXPAND_MULTI else []
for w, p in master[["war_id", "previous_war"]].dropna().itertuples(index=False):
    for q in _ids(p):
        if q >= 0 and q in WAR2EV and int(w) in WAR2EV: rec.append((WAR2EV[q], WAR2EV[int(w)]))
print("previous_war entries with several ids:", multi, "(expanded)" if EXPAND_MULTI else "(skipped)")
REC = np.array(sorted(set(rec)), dtype=int).reshape(-1, 2)
if len(REC):
    _wt = events.war_type.values[REC[:, 1]]
    print("recurrence edges by war_type of the later war:", dict(zip(*np.unique(_wt, return_counts=True))))
if len(REC) == 0: print("!! no previous_war column/links found: recurrence edges are empty (check the source file version).")

NA, NE = len(actors), len(events)
P_ALL = defaultdict(set)
for a, e in PART: P_ALL[e].add(a)
ev_start = events.start_year.values.astype(float)
ev_end = events.end_year.fillna(events.start_year).values.astype(float)
ev_fat = events.fatalities.fillna(0).values.astype(float)
print(f"actors={NA} events={NE} participation={len(PART)} rivalry={len(RIV)} recurrence={len(REC)}")
actors.to_csv(os.path.join(OUT, "actors.csv"), index=False); events.to_csv(os.path.join(OUT, "events.csv"), index=False)

# %%
# --- static event features (22-dim): attributes only; participant counts are not used because they reveal the links
def build_event_feats():
    wt = pd.get_dummies(events.war_type.fillna(-1).astype(int)).values.astype(float)
    oc = pd.get_dummies(events.outcome.fillna(-1).astype(int)).values.astype(float)
    num = np.c_[ev_start, ev_end, events.duration_years.fillna(0).values, np.log1p(ev_fat), (ev_fat == 0).astype(float)]
    num = (num - num.mean(0)) / (num.std(0) + 1e-8)
    hp = np.zeros(NE); hp[REC[:, 1]] = 1
    hn = np.zeros(NE); hn[REC[:, 0]] = 1
    return np.c_[wt, oc, num, hp, hn].astype(np.float32)
EV_X = build_event_feats()

# --- actor features (20-dim) are recomputed from the participation edges the model is allowed to see
WT_VALUES = sorted(events.war_type.dropna().unique())
EV_WT = events.war_type.map({v: i for i, v in enumerate(WT_VALUES)}).fillna(0).values.astype(int)
A_TYPE = np.stack([(actors.actor_type == t).values for t in ["state", "non_state", "coalition"]], 1).astype(float)
REC_EV = np.zeros(NE, bool); REC_EV[REC.ravel()] = True

def actor_raw(p, rv):
    a, e = p[:, 0], p[:, 1]
    deg = np.bincount(a, minlength=NA).astype(float)
    rdg = np.bincount(rv.ravel(), minlength=NA).astype(float) if len(rv) else np.zeros(NA)
    rinv = np.bincount(a[REC_EV[e]], minlength=NA).astype(float)
    ys = ev_start[e]
    first = np.full(NA, np.inf); np.minimum.at(first, a, ys)
    last = np.full(NA, -np.inf); np.maximum.at(last, a, ys)
    has = deg > 0
    fill = ev_start.mean()
    f = np.where(has, first, fill); l = np.where(has, last, fill)
    fat = ev_fat[e]
    tot = np.bincount(a, weights=fat, minlength=NA)
    mx = np.zeros(NA); np.maximum.at(mx, a, fat)
    wtc = np.zeros((NA, len(WT_VALUES))); np.add.at(wtc, (a, EV_WT[e]), 1)
    X = np.c_[A_TYPE, np.log1p(deg), np.log1p(rdg), np.log1p(rinv), f, l, l - f,
              np.log1p(tot), np.log1p(tot / np.maximum(deg, 1)), np.log1p(mx), np.log1p(wtc), has.astype(float)]
    return X, f, l, has, deg
DA = actor_raw(PART[:5], RIV[:1])[0].shape[1]; DE = EV_X.shape[1]
print("actor feature dim:", DA, " event feature dim:", DE)

# %% [markdown]
# ## 2. Splits, training-only message-passing graph, negatives
# Held-out (validation/test) links never enter message passing or actor features. Rivalry edges that would
# reveal a held-out link are removed. Every held-out positive gets one random and one hard negative
# (an actor active within ±10 years, matched on history status).

# %%
def make_split(kind, seed):
    if kind == "random":
        rng = np.random.RandomState(seed); perm = rng.permutation(len(PART)); n = len(PART)
        a, b = int(.7 * n), int(.85 * n)
        return PART[perm[:a]], PART[perm[a:b]], PART[perm[b:]]
    order = np.argsort(ev_start, kind="stable"); rank = np.empty(NE, int); rank[order] = np.arange(NE)
    r = rank[PART[:, 1]]; ta, tb = int(.7 * NE), int(.85 * NE)
    return PART[r < ta], PART[(r >= ta) & (r < tb)], PART[r >= tb]

class Ctx: pass

def make_ctx(kind, seed, frac=1.0):
    c = Ctx(); c.kind, c.seed = kind, seed
    c.tr, c.va, c.te = make_split(kind, seed)
    rng = np.random.RandomState(seed + 1000); c.rng = rng
    if frac < 1.0:
        c.tr = c.tr[rng.permutation(len(c.tr))[:max(10, int(frac * len(c.tr)))]]
    # rivalry edges (a,b) reveal that a and b fought in the SAME event. For any held-out (a,e) drop every
    # rivalry edge between a and the other participants of e.
    held = np.vstack([c.va, c.te]); drop = set()
    for a, e in held:
        for b in P_ALL[e]:
            if b != a: drop.add((min(a, b), max(a, b)))
    keep = np.array([(r[0], r[1]) not in drop for r in RIV])
    c.riv = RIV[keep]
    # rivalry rows implied by each TRAIN positive (to hide them together with the supervision edge in training)
    pair2row = {(r[0], r[1]): i for i, r in enumerate(c.riv)}
    c.implied = []
    for a, e in c.tr:
        rows = [pair2row[(min(a, b), max(a, b))] for b in P_ALL[e] if b != a and (min(a, b), max(a, b)) in pair2row]
        c.implied.append(np.array(rows, int))
    # ---- sanity checks: held-out links are not visible to the model ----
    trk = set(map(tuple, c.tr))
    assert not any((a, e) in trk for a, e in held), "held-out participation edge present in training graph"
    rs = set(map(tuple, c.riv))
    assert not any((min(a, b), max(a, b)) in rs for a, e in held for b in P_ALL[e] if b != a), "rivalry edge reveals a held-out link"
    # full-train features (used at inference and for standardisation)
    c.Xraw, c.f, c.l, c.has, c.deg = actor_raw(c.tr, c.riv)
    c.mu, c.sd = c.Xraw.mean(0), c.Xraw.std(0) + 1e-6
    c.tr_excl = defaultdict(set)
    for a, e in c.tr: c.tr_excl[e].add(a)
    c._cand = {}
    # fixed val/test negatives: 1 random + 1 hard per positive (excluding ALL known positives of that event)
    c.neg = {}
    for nm, pos in [("va", c.va), ("te", c.te)]:
        c.neg[nm + "_rand"] = sample_negs(c, pos, "rand", "all", 1)[:, 0]
        c.neg[nm + "_hard"] = sample_negs(c, pos, "hard", "all", 1)[:, 0]
    # training negative pool: POOL/2 random + POOL/2 hard per positive
    k = CFG["POOL"] // 2
    c.pool = np.concatenate([sample_negs(c, c.tr, "rand", "train", k), sample_negs(c, c.tr, "hard", "train", k)], 1)
    for nm, pos in [("va", c.va), ("te", c.te)]:
        for t in ("rand", "hard"):
            assert not any(int(n) in P_ALL[e] for n, (a, e) in zip(c.neg[f"{nm}_{t}"], pos)), "negative is a true link"
    return c

def cands(c, mode, which, e, strat=None):
    key = (mode, which, e, strat)
    if key not in c._cand:
        ok = np.ones(NA, bool)
        if mode == "hard":
            W = CFG["HARD_WINDOW"]; ok = (~c.has) | ((c.f <= ev_end[e] + W) & (c.l >= ev_start[e] - W))  # no-history actors stay candidates
            if strat is not None: ok &= (c.has == strat)   # matched negatives: same history status as the true actor
        ex = list(P_ALL[e] if which == "all" else c.tr_excl[e])
        if ex: ok[ex] = False
        cd = np.flatnonzero(ok)
        if len(cd) == 0:
            ok = np.ones(NA, bool); ok[list(P_ALL[e])] = False; cd = np.flatnonzero(ok)
        c._cand[key] = cd
    return c._cand[key]

def sample_negs(c, pos, mode, which, k):
    out = np.empty((len(pos), k), int)
    for i, (a, e) in enumerate(pos):
        out[i] = c.rng.choice(cands(c, mode, which, e, bool(c.has[a]) if mode == "hard" else None), k)
    return out

def build_graph(part_edges, riv_edges, use_rec=True):
    a = torch.as_tensor(part_edges[:, 0]); e = torch.as_tensor(part_edges[:, 1])
    r = torch.as_tensor(riv_edges.T.copy()) if len(riv_edges) else torch.zeros(2, 0, dtype=torch.long)
    ei = {("actor", "part", "event"): torch.stack([a, e]), ("event", "rev_part", "actor"): torch.stack([e, a]),
          ("actor", "riv", "actor"): torch.cat([r, r.flip(0)], 1)}
    if use_rec:
        R = torch.as_tensor(REC.T.copy())
        ei[("event", "rec", "event")] = R; ei[("event", "rev_rec", "event")] = R.flip(0)
    order = ["part", "rev_part", "riv", "rec", "rev_rec"]
    hei, het = [], []
    for k, v in ei.items():
        v = v.clone()
        if k[0] == "event": v[0] += NA
        if k[2] == "event": v[1] += NA
        hei.append(v); het.append(torch.full((v.size(1),), order.index(k[1])))
    g = dict(het={k: v.to(DEVICE) for k, v in ei.items()}, ei=torch.cat(hei, 1).to(DEVICE), et=torch.cat(het).to(DEVICE))
    return g

# %% [markdown]
# ## 3. Models

# %%
KINDS = {  # name: (encoder, decoder, use_rec)
    "gcn":            ("gcn", "mlp", True),         # homogeneous: one node space, relations merged
    "multiplex_rgcn": ("multiplex", "mlp", True),   # relation types, ONE shared input projection
    "hetsage":        ("hetsage", "mlp", True),     # typed projection + SAGE per relation
    "hgt":            ("hgt", "mlp", True),         # Heterogeneous Graph Transformer
    "mlp_features":   ("mlp", "mlp", True),         # no graph at all
    "hcg_dot":        ("hcg", "dot", True),         # GeoGraph-HCG with dot-product decoder
    "hcg_norec":      ("hcg", "mlp", False),        # GeoGraph-HCG without recurrence edges
    "hcg":            ("hcg", "mlp", True),         # GeoGraph-HCG (typed projection + R-GCN + MLP decoder)
}
ETYPES = [("actor", "part", "event"), ("event", "rev_part", "actor"), ("actor", "riv", "actor"),
          ("event", "rec", "event"), ("event", "rev_rec", "event")]
class Net(nn.Module):
    def __init__(s, enc, dec):
        super().__init__()
        H = CFG["H"]; s.enc, s.dec_kind, s.D = enc, dec, max(DA, DE)
        if enc in ("hcg", "hetsage", "hgt", "mlp"):
            s.pa, s.pe = nn.Linear(DA, H), nn.Linear(DE, H)
        else:
            s.sh = nn.Linear(s.D, H)
        if enc in ("hcg", "multiplex"): s.c1, s.c2 = RGCNConv(H, H, 5), RGCNConv(H, H, 5)
        elif enc == "gcn": s.c1, s.c2 = GCNConv(H, H), GCNConv(H, H)
        elif enc == "hetsage":
            s.c1 = HeteroConv({k: SAGEConv((-1, -1), H) for k in ETYPES}, aggr="sum")
            s.c2 = HeteroConv({k: SAGEConv((-1, -1), H) for k in ETYPES}, aggr="sum")
        elif enc == "hgt":
            md = (["actor", "event"], ETYPES)
            s.c1, s.c2 = HGTConv(H, H, md, heads=2), HGTConv(H, H, md, heads=2)
        if dec == "mlp":
            s.mlp = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Dropout(CFG["DROPOUT"]), nn.Linear(H, 1))
    def pad(s, x): return F.pad(x, (0, s.D - x.size(1)))
    def encode(s, xa, xe, g):
        dp = CFG["DROPOUT"]
        if s.enc in ("hcg", "hetsage", "hgt", "mlp"): ha, he = F.relu(s.pa(xa)), F.relu(s.pe(xe))
        else: ha, he = F.relu(s.sh(s.pad(xa))), F.relu(s.sh(s.pad(xe)))
        if s.enc == "mlp": return ha, he
        if s.enc in ("hcg", "multiplex", "gcn"):
            x = torch.cat([ha, he]); ei = g["ei"]
            x = F.dropout(F.relu(s.c1(x, ei, g["et"]) if s.enc != "gcn" else s.c1(x, ei)), dp, s.training)
            x = s.c2(x, ei, g["et"]) if s.enc != "gcn" else s.c2(x, ei)
            return x[:NA], x[NA:]
        xd = {"actor": ha, "event": he}; ed = g["het"]
        xd = s.c1(xd, ed); xd = {k: F.dropout(F.relu(v), dp, s.training) for k, v in xd.items()}
        xd = s.c2(xd, ed)
        return xd["actor"], xd["event"]
    def decode(s, za, ze, a, e):
        if s.dec_kind == "dot": return (za[a] * ze[e]).sum(-1)
        return s.mlp(torch.cat([za[a], ze[e]], -1)).squeeze(-1)

def tt(x): return torch.as_tensor(x, device=DEVICE)
def std_feats(c, X): return torch.tensor((X - c.mu) / c.sd, dtype=torch.float32, device=DEVICE)

def train_neural(c, name, record_hist=False):
    enc, dec, use_rec = KINDS[name]
    torch.manual_seed(c.seed); np.random.seed(c.seed)
    net = Net(enc, dec).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=CFG["LR"], weight_decay=CFG["WD"])
    xe = torch.tensor(EV_X, device=DEVICE)
    g_full = build_graph(c.tr, c.riv, use_rec); xa_full = std_feats(c, c.Xraw)
    ntr = len(c.tr); best, best_state, bad, hist = -1, None, 0, []
    va_a, va_e = tt(c.va[:, 0]), tt(c.va[:, 1])
    def val_scores():
        net.eval()
        with torch.no_grad():
            za, ze = net.encode(xa_full, xe, g_full)
            sp = net.decode(za, ze, va_a, va_e)
            sr = net.decode(za, ze, tt(c.neg["va_rand"]), va_e); sh = net.decode(za, ze, tt(c.neg["va_hard"]), va_e)
        return sp.cpu().numpy(), sr.cpu().numpy(), sh.cpu().numpy()
    for ep in range(1, CFG["EPOCHS"] + 1):
        net.train()
        # hide a random 20% of training edges from message passing and predict exactly those
        sel = c.rng.rand(ntr) < CFG["SUP_FRAC"]
        if sel.sum() == 0: sel[0] = True
        msg = c.tr[~sel]; rmask = np.ones(len(c.riv), bool)
        imp = [c.implied[i] for i in np.flatnonzero(sel) if len(c.implied[i])]
        if imp: rmask[np.concatenate(imp)] = False
        g = build_graph(msg, c.riv[rmask], use_rec)
        xa = std_feats(c, actor_raw(msg, c.riv[rmask])[0])
        za, ze = net.encode(xa, xe, g)
        sup = c.tr[sel]; col = c.rng.randint(0, CFG["POOL"], sel.sum())
        neg = c.pool[np.flatnonzero(sel), col]
        ps = net.decode(za, ze, tt(sup[:, 0]), tt(sup[:, 1])); ns = net.decode(za, ze, tt(neg), tt(sup[:, 1]))
        loss = F.binary_cross_entropy_with_logits(torch.cat([ps, ns]), torch.cat([torch.ones_like(ps), torch.zeros_like(ns)]))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % CFG["EVAL_EVERY"] == 0 or ep == CFG["EPOCHS"]:
            sp, sr, sh = val_scores()
            auc = 0.5 * (roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sh))], np.r_[sp, sh]) +
                         roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sr))], np.r_[sp, sr]))
            if record_hist:
                vl = F.binary_cross_entropy_with_logits(torch.tensor(np.r_[sp, sh]), torch.tensor(np.r_[np.ones(len(sp)), np.zeros(len(sh))])).item()
                hist.append(dict(epoch=ep, train_loss=loss.item(), val_loss=vl, val_auc=auc))
            if auc > best: best, bad = auc, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= CFG["PATIENCE"]: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): za, ze = net.encode(xa_full, xe, g_full)
    def scorer(a, e):
        out = []
        with torch.no_grad():
            for i in range(0, len(a), 200000):
                out.append(net.decode(za, ze, tt(a[i:i + 200000]), tt(e[i:i + 200000])).cpu().numpy())
        return np.concatenate(out)
    return scorer, hist

# ---- non-graph baselines
def pair_feats(c, Xraw, f, l, has, a, e):
    W = CFG["HARD_WINDOW"]
    Xs = (Xraw - c.mu) / c.sd
    ov = (has[a] & (f[a] <= ev_end[e] + W) & (l[a] >= ev_start[e] - W)).astype(float)
    return np.c_[Xs[a], EV_X[e], ov, ev_start[e] - f[a], l[a] - ev_end[e]]

def train_tabular(c, name):
    K = 5; fold = c.rng.randint(0, K, len(c.tr)); X, y = [], []
    for k in range(K):  # out-of-fold actor features: the target edge never contributes to its own features
        m = fold != k; msg = c.tr[m]; rm = np.ones(len(c.riv), bool)
        imp = [c.implied[i] for i in np.flatnonzero(~m) if len(c.implied[i])]
        if imp: rm[np.concatenate(imp)] = False
        Xr, f, l, h, _ = actor_raw(msg, c.riv[rm]); pos = c.tr[~m]; idx = np.flatnonzero(~m)
        for col in (0, CFG["POOL"] // 2):
            X.append(pair_feats(c, Xr, f, l, h, pos[:, 0], pos[:, 1])); y.append(np.ones(len(pos)))
            ng = c.pool[idx, col]; X.append(pair_feats(c, Xr, f, l, h, ng, pos[:, 1])); y.append(np.zeros(len(pos)))
    X, y = np.vstack(X), np.concatenate(y)
    if name == "logreg": mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    else: mdl = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                  random_state=c.seed, n_jobs=2, verbosity=0)
    mdl.fit(X, y)
    def scorer(a, e): return mdl.predict_proba(pair_feats(c, c.Xraw, c.f, c.l, c.has, a, e))[:, 1]
    return scorer

def train_heuristic(c, name):
    trset = set(map(tuple, c.tr)); nb = defaultdict(list)
    for s_, t_ in REC: nb[s_].append(t_); nb[t_].append(s_)
    def scorer(a, e):
        s = np.log1p(c.deg[a])
        if name == "recurrence+popularity":
            flag = np.array([any((ai, n) in trset for n in nb[ei]) for ai, ei in zip(a, e)], float)
            s = s + 1000 * flag
        return s
    return scorer

METHODS = ["popularity", "recurrence+popularity", "logreg", "xgboost"] + list(KINDS)
def fit_method(c, m, hist=False):
    if m == "popularity" or m == "recurrence+popularity": return train_heuristic(c, m), []
    if m in ("logreg", "xgboost"): return train_tabular(c, m), []
    return train_neural(c, m, hist)

# %% [markdown]
# ## 4. Metrics (binary @ validation-tuned threshold, AUC/AP, filtered ranking MRR/Hits@k)

# %%
def tune_thr(sp, sn):
    s = np.r_[sp, sn]; y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    cand = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
    accs = [((s >= t) == y).mean() for t in cand]; return cand[int(np.argmax(accs))]
def set_metrics(sp, sn, thr):
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]; s = np.r_[sp, sn]; p = s >= thr
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(acc=(p == y).mean(), f1=2 * pr * rc / max(pr + rc, 1e-12), auc=roc_auc_score(y, s), ap=average_precision_score(y, s))
def ranking(scorer, pos):
    ev = np.unique(pos[:, 1]); ix = {e: i for i, e in enumerate(ev)}
    S = scorer(np.tile(np.arange(NA), len(ev)), np.repeat(ev, NA)).reshape(len(ev), NA); r = []
    for a, e in pos:
        s = S[ix[e]].copy(); t = s[a]; m = np.zeros(NA, bool); m[list(P_ALL[e])] = True; m[a] = False; s[m] = -np.inf
        r.append(1 + (s > t).sum() + 0.5 * ((s == t).sum() - 1))
    r = np.array(r); return dict(mrr=(1 / r).mean(), h1=(r <= 1).mean(), h3=(r <= 3).mean(), h10=(r <= 10).mean())
def evaluate(c, scorer):
    sc = lambda pos, ng: scorer(ng if ng is not None else pos[:, 0], pos[:, 1])
    out = {}
    sp_v, sp_t = sc(c.va, None), sc(c.te, None)
    for tag in ("hard", "rand"):
        thr = tune_thr(sp_v, sc(c.va, c.neg["va_" + tag]))
        m = set_metrics(sp_t, sc(c.te, c.neg["te_" + tag]), thr)
        out.update({f"{tag}_{k}": v for k, v in m.items()})
    out.update(ranking(scorer, c.te)); return out

# %% [markdown]
# ## 5. Main benchmark: random edge split (20 repeated splits)

# %%
def run(kind, n_splits, methods=METHODS, frac=1.0, seed0=0, keep_hist=True, tag="main"):
    rows, hists = [], {}
    for i in range(n_splits):
        seed = seed0 + i; t0 = time.time(); c = make_ctx(kind, seed, frac)
        for m in methods:
            sc, h = fit_method(c, m, hist=(keep_hist and i == 0 and m == "hcg"))
            if h: hists[m] = h
            rows.append(dict(split=kind, seed=seed, model=m, frac=frac, **evaluate(c, sc)))
        print(f"[{kind}] split {i+1}/{n_splits} done in {time.time()-t0:.0f}s | train/val/test = {len(c.tr)}/{len(c.va)}/{len(c.te)}")
        pd.DataFrame(rows).to_csv(f"{OUT}/results_{kind}_{tag}.csv", index=False)
    return pd.DataFrame(rows), hists
res_rand, hist_rand = run("random", CFG["N_SPLITS"])

# %%
def summary(df, cols=("hard_acc", "hard_f1", "hard_auc", "hard_ap", "rand_acc", "rand_auc", "mrr", "h1", "h3", "h10")):
    g = df.groupby("model")[list(cols)].agg(["mean", "std"])
    t = pd.DataFrame({c_: g[c_]["mean"].map("{:.3f}".format) + " ± " + g[c_]["std"].map("{:.3f}".format) for c_ in cols})
    return t.loc[[m for m in METHODS if m in t.index]]
tab_rand = summary(res_rand); tab_rand.to_csv(f"{OUT}/table_random.csv"); print(tab_rand.to_string())

# %% [markdown]
# ## 6. Main benchmark: temporal split (train = earliest 70% of wars, val = next 15%, test = latest 15%)

# %%
res_temp, hist_temp = run("temporal", CFG["N_SPLITS"])
tab_temp = summary(res_temp); tab_temp.to_csv(f"{OUT}/table_temporal.csv"); print(tab_temp.to_string())
_c = make_ctx("temporal", 0)
print("temporal cutoffs (start year): train <=", ev_start[_c.tr[:, 1]].max(), "| val up to", ev_start[_c.va[:, 1]].max(),
      "| test from", ev_start[_c.te[:, 1]].min(), "| #pos train/val/test:", len(_c.tr), len(_c.va), len(_c.te))

# %% [markdown]
# ## 7. Additional baselines: HAN and RE-GCN-style (lite)

# %%
# HAN (meta-path attention) and an RE-GCN-style temporal baseline, trained with the same protocol
import scipy.sparse as sp
from torch_geometric.nn import HANConv

K_SNAP = 6
_q = np.quantile(ev_start, np.linspace(0, 1, K_SNAP + 1)[1:-1])
EV_BUCKET = np.searchsorted(_q, ev_start, side="right")          # snapshot id per event (0..K_SNAP-1)

def _ei(x, y): return torch.as_tensor(np.vstack([x, y]), dtype=torch.long, device=DEVICE)

class HANNet(nn.Module):
    """HAN: node-level + semantic-level attention over metapaths A-E-A, E-A-E, A-riv-A, E-rec-E."""
    def __init__(s):
        super().__init__(); H = CFG["H"]
        s.pa, s.pe = nn.Linear(DA, H), nn.Linear(DE, H)
        md = (["actor", "event"], [("actor", "aea", "actor"), ("actor", "riv", "actor"),
                                   ("event", "eae", "event"), ("event", "rec", "event")])
        s.c1 = HANConv(H, H, md, heads=2); s.c2 = HANConv(H, H, md, heads=2)
        s.mlp = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Dropout(CFG["DROPOUT"]), nn.Linear(H, 1))
    def encode(s, xa, xe, msg, rv):
        A = sp.csr_matrix((np.ones(len(msg)), (msg[:, 0], msg[:, 1])), shape=(NA, NE))
        aea = (A @ A.T).tocoo(); m = aea.row != aea.col
        eae = (A.T @ A).tocoo(); m2 = eae.row != eae.col
        r = rv.T if len(rv) else np.zeros((2, 0), int)
        ed = {("actor", "aea", "actor"): _ei(aea.row[m], aea.col[m]),
              ("actor", "riv", "actor"): _ei(np.r_[r[0], r[1]], np.r_[r[1], r[0]]),
              ("event", "eae", "event"): _ei(eae.row[m2], eae.col[m2]),
              ("event", "rec", "event"): _ei(np.r_[REC[:, 0], REC[:, 1]], np.r_[REC[:, 1], REC[:, 0]])}
        x = {"actor": F.relu(s.pa(xa)), "event": F.relu(s.pe(xe))}
        x = s.c1(x, ed); x = {k: F.dropout(F.relu(torch.nan_to_num(v)), CFG["DROPOUT"], s.training) for k, v in x.items()}
        x = s.c2(x, ed); return torch.nan_to_num(x["actor"]), torch.nan_to_num(x["event"])
    def decode(s, za, ze, a, e): return s.mlp(torch.cat([za[a], ze[e]], -1)).squeeze(-1)

class TKGNet(nn.Module):
    """RE-GCN-style (lite): actor states evolve through K chronological snapshots,
    h_t = GRU(RGCN(h_{t-1}, G_t), h_{t-1}); G_t = participation edges of the wars in bucket t + rivalry edges."""
    def __init__(s):
        super().__init__(); H = CFG["H"]
        s.pa, s.pe = nn.Linear(DA, H), nn.Linear(DE, H)
        s.rg = RGCNConv(H, H, 3); s.gru = nn.GRUCell(H, H)
        s.mlp = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Dropout(CFG["DROPOUT"]), nn.Linear(H, 1))
    def encode(s, xa, xe, msg, rv):
        h, he = F.relu(s.pa(xa)), F.relu(s.pe(xe))
        r = rv.T if len(rv) else np.zeros((2, 0), int)
        for t in range(K_SNAP):
            m = msg[EV_BUCKET[msg[:, 1]] == t]
            if len(m) == 0: continue
            a, e = m[:, 0], m[:, 1] + NA
            src = np.r_[a, e, r[0], r[1]]; dst = np.r_[e, a, r[1], r[0]]
            et = np.r_[np.zeros(len(a), int), np.ones(len(a), int), np.full(2 * r.shape[1], 2)]
            ei = _ei(src, dst); et = torch.as_tensor(et, device=DEVICE)
            out = F.relu(s.rg(torch.cat([h, he]), ei, et))[:NA]
            h = s.gru(F.dropout(out, CFG["DROPOUT"], s.training), h)
        return h, he
    def decode(s, za, ze, a, e): return s.mlp(torch.cat([za[a], ze[e]], -1)).squeeze(-1)

def train_custom(c, Model):
    torch.manual_seed(c.seed); np.random.seed(c.seed)
    net = Model().to(DEVICE); opt = torch.optim.Adam(net.parameters(), lr=CFG["LR"], weight_decay=CFG["WD"])
    xe = torch.tensor(EV_X, device=DEVICE); xa_full = std_feats(c, c.Xraw)
    ntr = len(c.tr); best, state, bad = -1, None, 0
    va_a, va_e = tt(c.va[:, 0]), tt(c.va[:, 1])
    for ep in range(1, CFG["EPOCHS"] + 1):
        net.train()
        sel = c.rng.rand(ntr) < CFG["SUP_FRAC"]
        if sel.sum() == 0: sel[0] = True
        msg = c.tr[~sel]; rmask = np.ones(len(c.riv), bool)
        imp = [c.implied[i] for i in np.flatnonzero(sel) if len(c.implied[i])]
        if imp: rmask[np.concatenate(imp)] = False
        rv = c.riv[rmask]; xa = std_feats(c, actor_raw(msg, rv)[0])
        za, ze = net.encode(xa, xe, msg, rv)
        sup = c.tr[sel]; neg = c.pool[np.flatnonzero(sel), c.rng.randint(0, CFG["POOL"], sel.sum())]
        ps = net.decode(za, ze, tt(sup[:, 0]), tt(sup[:, 1])); ns = net.decode(za, ze, tt(neg), tt(sup[:, 1]))
        loss = F.binary_cross_entropy_with_logits(torch.cat([ps, ns]), torch.cat([torch.ones_like(ps), torch.zeros_like(ns)]))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % CFG["EVAL_EVERY"] == 0 or ep == CFG["EPOCHS"]:
            net.eval()
            with torch.no_grad():
                za, ze = net.encode(xa_full, xe, c.tr, c.riv)
                sp_ = net.decode(za, ze, va_a, va_e).cpu().numpy()
                sr = net.decode(za, ze, tt(c.neg["va_rand"]), va_e).cpu().numpy(); sh = net.decode(za, ze, tt(c.neg["va_hard"]), va_e).cpu().numpy()
            auc = 0.5 * (roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(sh))], np.r_[sp_, sh]) +
                         roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(sr))], np.r_[sp_, sr]))
            if auc > best: best, bad, state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= CFG["PATIENCE"]: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): za, ze = net.encode(xa_full, xe, c.tr, c.riv)
    def scorer(a, e):
        out = []
        with torch.no_grad():
            for i in range(0, len(a), 200000):
                out.append(net.decode(za, ze, tt(a[i:i + 200000]), tt(e[i:i + 200000])).cpu().numpy())
        return np.concatenate(out)
    return scorer

rows = []
for kind in ("random", "temporal"):
    for i in range(CFG["N_SPLITS"]):          # same seeds/splits as the main runs
        c = make_ctx(kind, i)
        for nm, M in (("han", HANNet), ("tkg_lite", TKGNet)):
            rows.append(dict(split=kind, seed=i, model=nm, frac=1.0, **evaluate(c, train_custom(c, M))))
        print(f"[{kind}] seed {i+1}/{CFG['N_SPLITS']} done")
        pd.DataFrame(rows).to_csv(f"{OUT}/results_extra_baselines.csv", index=False)
extra = pd.DataFrame(rows)
# merge into the main result tables
res_rand = pd.concat([res_rand, extra[extra.split == "random"]], ignore_index=True)
res_temp = pd.concat([res_temp, extra[extra.split == "temporal"]], ignore_index=True)
METHODS = METHODS + ["han", "tkg_lite"]
for kind, df in (("random", res_rand), ("temporal", res_temp)):
    df.to_csv(f"{OUT}/results_{kind}_all_models.csv", index=False)
    t = summary(df); t.to_csv(f"{OUT}/table_{kind}.csv"); print(f"\n== {kind} (all models) ==\n{t.to_string()}")

# %% [markdown]
# ## 8. Statistics
# GeoGraph-HCG vs the strongest baseline (paired Wilcoxon over splits, Holm-corrected, Cohen's dz)

# %%
def sig_table(df, target="hcg", metrics=("hard_acc", "hard_f1", "hard_auc", "hard_ap", "mrr", "h10"),
              exclude=("hcg_dot", "hcg_norec", "hcg")):
    base = [m for m in df.model.unique() if m not in exclude]
    best = df[df.model.isin(base)].groupby("model")["hard_auc"].mean().idxmax()
    rows = []
    for mt in metrics:
        a = df[df.model == target].sort_values("seed")[mt].values; b = df[df.model == best].sort_values("seed")[mt].values
        d = a - b
        p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(metric=mt, strongest_baseline=best, baseline=b.mean(), hcg=a.mean(), delta=d.mean(),
                         dz=d.mean() / (d.std(ddof=1) + 1e-12), p=p))
    t = pd.DataFrame(rows); order = np.argsort(t.p.values); m = len(t); adj = np.empty(m); run_max = 0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * t.p.values[i]); adj[i] = min(1.0, run_max)
    t["p_holm"] = adj; return t
for nm, df in [("random", res_rand), ("temporal", res_temp)]:
    t = sig_table(df); t.to_csv(f"{OUT}/significance_{nm}.csv", index=False); print(nm); print(t.round(4).to_string(), "\n")

# %% [markdown]
# ## 9. Ablations (decoder, graph formulation, recurrence) on both splits

# %%
ABL = ["hcg_dot", "gcn", "multiplex_rgcn", "hetsage", "hgt", "han", "hcg_norec", "hcg"]
for kind, df in (("random", res_rand), ("temporal", res_temp)):
    t = summary(df[df.model.isin(ABL)], ("hard_acc", "hard_f1", "hard_auc", "hard_ap", "mrr"))
    t.to_csv(f"{OUT}/table_ablation_{kind}.csv"); print(f"\n== ablation, {kind} ==\n{t.to_string()}")
    for other, label in (("hcg_dot", "decoder (MLP vs dot)"), ("hcg_norec", "recurrence edges (with vs without)")):
        a = df[df.model == "hcg"].sort_values("seed"); b = df[df.model == other].sort_values("seed")
        for mt in ("hard_auc", "mrr"):
            d = a[mt].values - b[mt].values
            print(f"  {label}, {mt}: mean delta = {d.mean():+.4f}, p = {wilcoxon(a[mt].values, b[mt].values).pvalue:.4g}")
print("recurrence edges:", len(REC), "of", len(PART) + len(RIV) + len(REC), "relations")

# %%
# GeoGraph-HCG vs every other model (paired Wilcoxon, Holm across models), TOST equivalence (margin 0.01 ROC-AUC),
# and Friedman test with Nemenyi critical difference on hard-negative ROC-AUC
from scipy.stats import friedmanchisquare, rankdata, ttest_1samp, studentized_range
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run_max = 0
    for r, i in enumerate(o): run_max = max(run_max, (m - r) * p[i]); adj[i] = min(1.0, run_max)
    return adj
def tost(d, margin):
    lo = ttest_1samp(d, -margin, alternative="greater").pvalue; hi = ttest_1samp(d, margin, alternative="less").pvalue
    return max(lo, hi)
for kind, df in (("random", res_rand), ("temporal", res_temp)):
    piv = df.pivot_table(index="seed", columns="model", values="hard_auc")
    piv = piv[[m for m in METHODS if m in piv.columns and m != "recurrence+popularity"]].dropna()
    rows = []
    for m in piv.columns:
        if m == "hcg": continue
        d = piv["hcg"].values - piv[m].values
        rows.append(dict(model=m, delta=d.mean(), dz=d.mean() / (d.std(ddof=1) + 1e-12),
                         p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0, p_tost_0p01=tost(d, 0.01)))
    pw = pd.DataFrame(rows); pw["p_holm"] = holm(pw.p.values)
    pw.to_csv(f"{OUT}/paired_hcg_vs_models_{kind}.csv", index=False)
    ranks = np.vstack([rankdata(-r) for r in piv.values]); k, n = piv.shape[1], piv.shape[0]
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2); cd = q * np.sqrt(k * (k + 1) / (6 * n))
    fr = friedmanchisquare(*[piv[m].values for m in piv.columns])
    rk = pd.Series(ranks.mean(0), index=piv.columns).sort_values()
    rk.rename("mean_rank").to_csv(f"{OUT}/friedman_ranks_{kind}.csv")
    print(f"\n== {kind}: GeoGraph-HCG minus model (hard-negative ROC-AUC) ==\n{pw.round(4).to_string(index=False)}")
    print(f"Friedman chi2={fr.statistic:.2f}, p={fr.pvalue:.2g}; Nemenyi CD={cd:.2f} ({k} models, {n} splits)")
    print(rk.round(2).to_string())

# %% [markdown]
# ## 10. Error analysis

# %%
# Per-positive error analysis by actor history, actor type, war type and era
def per_positive(c, scorer):
    ev = np.unique(c.te[:, 1]); ix = {e: i for i, e in enumerate(ev)}
    S = scorer(np.tile(np.arange(NA), len(ev)), np.repeat(ev, NA)).reshape(len(ev), NA)
    ranks = []
    for a, e in c.te:
        s = S[ix[e]].copy(); t = s[a]; m = np.zeros(NA, bool); m[list(P_ALL[e])] = True; m[a] = False; s[m] = -np.inf
        ranks.append(1 + (s > t).sum() + 0.5 * ((s == t).sum() - 1))
    sp_ = scorer(c.te[:, 0], c.te[:, 1])
    win_h = (sp_ > scorer(c.neg["te_hard"], c.te[:, 1])) + 0.5 * (sp_ == scorer(c.neg["te_hard"], c.te[:, 1]))
    win_r = (sp_ > scorer(c.neg["te_rand"], c.te[:, 1])) + 0.5 * (sp_ == scorer(c.neg["te_rand"], c.te[:, 1]))
    return np.array(ranks), win_h, win_r

def era_of(y): return "<1900" if y < 1900 else "1900-45" if y < 1946 else "1946-89" if y < 1990 else "1990+"
ATYPES = np.array(actors.actor_type.values)
WTN = np.array([str(WT_VALUES[i]) for i in EV_WT])
MODELS_EA = ["popularity", "xgboost", "hcg"]
recs = []
for kind in ("random", "temporal"):
    for i in range(CFG["N_ANALYSIS"]):
        c = make_ctx(kind, i)
        for m in MODELS_EA:
            r, wh, wr = per_positive(c, fit_method(c, m)[0])
            a, e = c.te[:, 0], c.te[:, 1]
            recs.append(pd.DataFrame(dict(split=kind, seed=i, model=m, rr=1 / r, hit10=(r <= 10).astype(float),
                pair_hard=wh.astype(float), pair_rand=wr.astype(float),
                actor_type=ATYPES[a], history=np.where(c.has[a], "has history", "cold-start"),
                war_type=WTN[e], era=[era_of(y) for y in ev_start[e]])))
EA = pd.concat(recs); EA.to_csv(f"{OUT}/error_analysis_rows.csv", index=False)
for grp in ["history", "actor_type", "war_type", "era"]:
    t = EA.groupby(["split", grp, "model"]).agg(n=("rr", "size"), mrr=("rr", "mean"), hit10=("hit10", "mean"),
                                                 pair_hard=("pair_hard", "mean")).round(3)
    t = t.reset_index().pivot_table(index=["split", grp], columns="model", values=["pair_hard", "mrr"])
    n = EA[EA.model == "hcg"].groupby(["split", grp]).size().rename("n_test_pos")
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.join(n); t.to_csv(f"{OUT}/error_by_{grp}.csv")
    print(f"\n=== by {grp}  (pair_hard = accuracy vs the matched hard negative; mean over {CFG['N_ANALYSIS']} seeds pooled) ===")
    print(t.round(3).to_string())

# %% [markdown]
# ## 11. Negative-sampling sensitivity

# %%
# Sensitivity to the hard-negative time window and to the training negative-pool size
SENS_SEEDS = CFG["N_SENS"]
SENS_MODELS = ["popularity", "xgboost", "hcg"]
configs = [("window=5", dict(HARD_WINDOW=5)), ("window=10 (default)", dict()), ("window=20", dict(HARD_WINDOW=20)),
           ("pool=4", dict(POOL=4)), ("pool=16", dict(POOL=16))]
_orig = dict(CFG); rows = []
try:
    for tag, upd in configs:
        CFG.update(_orig); CFG.update(upd)
        for kind in ("random", "temporal"):
            for i in range(SENS_SEEDS):
                c = make_ctx(kind, i)
                for m in SENS_MODELS:
                    rows.append(dict(config=tag, split=kind, seed=i, model=m, **evaluate(c, fit_method(c, m)[0])))
            print(f"{tag} | {kind} done")
        pd.DataFrame(rows).to_csv(f"{OUT}/negative_sensitivity.csv", index=False)
finally:
    CFG.update(_orig)
sens = pd.DataFrame(rows)
for kind in ("random", "temporal"):
    for met in ("hard_auc", "mrr"):
        t = sens[sens.split == kind].pivot_table(index="config", columns="model", values=met, aggfunc="mean")
        t = t.loc[[tg for tg, _ in configs]]
        print(f"\n== {kind}: {met} (mean over {SENS_SEEDS} seeds) ==\n{t.round(3).to_string()}")

# %% [markdown]
# ## 12. Model variants and validation-fitted score combination

# %%
# Variants selected on validation only: popularity-aware decoder, type-matched negatives,
# and a validation-fitted logistic combination of the model score with actor popularity and history
from sklearn.linear_model import LogisticRegression
A_TIDX = A_TYPE.argmax(1)

class Net2(Net):
    """HCG + explicit popularity / actor-type prior in the decoder (learned scalar weight + per-type bias)."""
    def __init__(s, bias):
        super().__init__("hcg", "mlp"); s.use_bias = bias
        s.w = nn.Parameter(torch.zeros(1)); s.tb = nn.Parameter(torch.zeros(3)); s.ld = None
        s.tidx = torch.as_tensor(A_TIDX, device=DEVICE)
    def decode(s, za, ze, a, e):
        o = super().decode(za, ze, a, e)
        return o + s.w * s.ld[a] + s.tb[s.tidx[a]] if s.use_bias else o

def type_matched_pool(c):
    """training pool: 4 random + 2 hard + 2 hard negatives of the SAME actor type (and history status) as the true actor"""
    k = CFG["POOL"] // 4
    P = np.empty((len(c.tr), CFG["POOL"]), int)
    base = np.concatenate([sample_negs(c, c.tr, "rand", "train", 2 * k), sample_negs(c, c.tr, "hard", "train", k)], 1)
    P[:, :3 * k] = base
    for i, (a, e) in enumerate(c.tr):
        cd = cands(c, "hard", "train", e, bool(c.has[a])); same = cd[A_TIDX[cd] == A_TIDX[a]]
        P[i, 3 * k:] = c.rng.choice(same if len(same) else cd, k)
    return P

def train_hcg2(c, bias, tm):
    torch.manual_seed(c.seed); np.random.seed(c.seed)
    net = Net2(bias).to(DEVICE); opt = torch.optim.Adam(net.parameters(), lr=CFG["LR"], weight_decay=CFG["WD"])
    xe = torch.tensor(EV_X, device=DEVICE); pool = type_matched_pool(c) if tm else c.pool
    g_full = build_graph(c.tr, c.riv, True); xa_full = std_feats(c, c.Xraw)
    ld_full = torch.tensor(np.log1p(c.deg), dtype=torch.float32, device=DEVICE)
    ntr = len(c.tr); best, state, bad = -1, None, 0; va_a, va_e = tt(c.va[:, 0]), tt(c.va[:, 1])
    for ep in range(1, CFG["EPOCHS"] + 1):
        net.train()
        sel = c.rng.rand(ntr) < CFG["SUP_FRAC"]
        if sel.sum() == 0: sel[0] = True
        msg = c.tr[~sel]; rmask = np.ones(len(c.riv), bool)
        imp = [c.implied[i] for i in np.flatnonzero(sel) if len(c.implied[i])]
        if imp: rmask[np.concatenate(imp)] = False
        g = build_graph(msg, c.riv[rmask], True); xa = std_feats(c, actor_raw(msg, c.riv[rmask])[0])
        net.ld = torch.tensor(np.log1p(np.bincount(msg[:, 0], minlength=NA)), dtype=torch.float32, device=DEVICE)
        za, ze = net.encode(xa, xe, g)
        sup = c.tr[sel]; neg = pool[np.flatnonzero(sel), c.rng.randint(0, CFG["POOL"], sel.sum())]
        ps = net.decode(za, ze, tt(sup[:, 0]), tt(sup[:, 1])); ns = net.decode(za, ze, tt(neg), tt(sup[:, 1]))
        loss = F.binary_cross_entropy_with_logits(torch.cat([ps, ns]), torch.cat([torch.ones_like(ps), torch.zeros_like(ns)]))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % CFG["EVAL_EVERY"] == 0 or ep == CFG["EPOCHS"]:
            net.eval(); net.ld = ld_full
            with torch.no_grad():
                za, ze = net.encode(xa_full, xe, g_full)
                sp_ = net.decode(za, ze, va_a, va_e).cpu().numpy()
                sr = net.decode(za, ze, tt(c.neg["va_rand"]), va_e).cpu().numpy(); sh = net.decode(za, ze, tt(c.neg["va_hard"]), va_e).cpu().numpy()
            auc = 0.5 * (roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(sh))], np.r_[sp_, sh]) +
                         roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(sr))], np.r_[sp_, sr]))
            if auc > best: best, bad, state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= CFG["PATIENCE"]: break
    net.load_state_dict(state); net.eval(); net.ld = ld_full
    with torch.no_grad(): za, ze = net.encode(xa_full, xe, g_full)
    def scorer(a, e):
        out = []
        with torch.no_grad():
            for i in range(0, len(a), 200000):
                out.append(net.decode(za, ze, tt(a[i:i + 200000]), tt(e[i:i + 200000])).cpu().numpy())
        return np.concatenate(out)
    return scorer

def make_stacker(c, base):
    """validation-fitted logistic stacker over [base score, log popularity, has-history, interaction] — no test data used"""
    def feats(a, e):
        s = base(a, e); ld = np.log1p(c.deg[a]); h = c.has[a].astype(float)
        return np.c_[s, ld, h, s * h, ld * h]
    Xp = feats(c.va[:, 0], c.va[:, 1]); Xn = np.vstack([feats(c.neg["va_rand"], c.va[:, 1]), feats(c.neg["va_hard"], c.va[:, 1])])
    X = np.vstack([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    return lambda a, e: lr.decision_function(feats(a, e))

def val_auc(c, sc):
    sp_ = sc(c.va[:, 0], c.va[:, 1])
    return np.mean([roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(sp_))], np.r_[sp_, sc(c.neg["va_" + t], c.va[:, 1])]) for t in ("hard", "rand")])

V2 = {"hcg (reference)": (False, False), "hcg+pop-bias": (True, False), "hcg+type-matched-neg": (False, True), "hcg+pop-bias+tm-neg": (True, True)}
rows = []
for kind in ("random", "temporal"):
    for i in range(CFG["N_SPLITS"]):
        c = make_ctx(kind, i); scs = {}
        for nm, (b, tm) in V2.items(): scs[nm] = train_hcg2(c, b, tm)
        for nm in list(scs): scs[nm + " +stack"] = make_stacker(c, scs[nm])
        for nm, sc in scs.items():
            r = dict(split=kind, seed=i, model=nm, val_auc=val_auc(c, sc), **evaluate(c, sc))
            if True:
                _, wh, _ = per_positive(c, sc); at = A_TIDX[c.te[:, 0]]
                r.update(pair_hard_state=wh[at == 0].mean() if (at == 0).any() else np.nan,
                         pair_hard_nonstate=wh[at == 1].mean() if (at == 1).any() else np.nan,
                         pair_hard_coalition=wh[at == 2].mean() if (at == 2).any() else np.nan)
            rows.append(r)
        print(f"[{kind}] seed {i+1}/{CFG['N_SPLITS']} done")
        pd.DataFrame(rows).to_csv(f"{OUT}/results_hcg_v2.csv", index=False)
v2 = pd.DataFrame(rows)
cols = [c_ for c_ in ["val_auc", "hard_auc", "hard_acc", "rand_auc", "mrr", "h10", "pair_hard_nonstate", "pair_hard_coalition"] if c_ in v2]
for kind in ("random", "temporal"):
    g = v2[v2.split == kind].groupby("model")[cols].agg(["mean", "std"])
    print(f"\n== {kind} ==")
    print(pd.DataFrame({k: g[k]["mean"].map("{:.3f}".format) + " ± " + g[k]["std"].map("{:.3f}".format) for k in cols}).to_string())
sel = v2.groupby("model").val_auc.mean().idxmax()
print("\nVariant selected by mean VALIDATION AUC (both splits pooled):", sel)

# %%
# the same validation-fitted combination applied to the strongest baselines
STACK_BASE = ["multiplex_rgcn", "hetsage", "hgt", "mlp_features", "xgboost"]
rows = []
for kind in ("random", "temporal"):
    for i in range(CFG["N_SPLITS"]):
        c = make_ctx(kind, i)
        for m in STACK_BASE:
            sc = fit_method(c, m)[0]
            for nm, f in ((m, sc), (m + " +stack", make_stacker(c, sc))):
                rows.append(dict(split=kind, seed=i, model=nm, val_auc=val_auc(c, f), **evaluate(c, f)))
        print(f"[{kind}] seed {i+1}/{CFG['N_SPLITS']} done")
        pd.DataFrame(rows).to_csv(f"{OUT}/results_stacked_baselines.csv", index=False)
stk = pd.DataFrame(rows)
print(stk.pivot_table(index="model", columns="split", values=["hard_auc", "mrr"]).round(3).to_string())

# %% [markdown]
# ## 13. Cost, data efficiency and calibration

# %%
# Computational cost, data efficiency and probability calibration
import time
from sklearn.metrics import brier_score_loss

# ---- (1) COST: parameters, training time (fixed 20 epochs), inference time ----
def n_params(m, c):  # lazy layers (SAGE/HGT) are materialised by one forward pass
    xa, xe = std_feats(c, c.Xraw), torch.tensor(EV_X, device=DEVICE); m.eval()
    with torch.no_grad():
        if isinstance(m, (HANNet, TKGNet)): m.encode(xa, xe, c.tr, c.riv)
        else: m.encode(xa, xe, build_graph(c.tr, c.riv, True))
    return sum(p.numel() for p in m.parameters())
ctors = {k: (lambda k=k: Net(KINDS[k][0], KINDS[k][1])) for k in ["gcn", "multiplex_rgcn", "hetsage", "hgt", "mlp_features", "hcg", "hcg_dot"]}
ctors["han"] = HANNet; ctors["tkg_lite"] = TKGNet
_o = dict(CFG); CFG.update(EPOCHS=20, EVAL_EVERY=5, PATIENCE=10**6)
cost_rows = []
c = make_ctx("random", 0)
for nm in ctors:
    npar = n_params(ctors[nm]().to(DEVICE), c); ts, ti = [], []
    for rep in range(3):
        c.rng = np.random.RandomState(rep)
        t0 = time.time()
        sc = (train_custom(c, HANNet if nm == "han" else TKGNet) if nm in ("han", "tkg_lite") else train_neural(c, nm)[0])
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        ts.append(time.time() - t0)
        t0 = time.time(); ranking(sc, c.te); ti.append(time.time() - t0)
    cost_rows.append(dict(model=nm, params=npar, train_s_20ep=np.mean(ts), rank_inference_s=np.mean(ti)))
CFG.update(_o)
cost = pd.DataFrame(cost_rows).sort_values("params"); cost.to_csv(f"{OUT}/cost.csv", index=False)
print("== COST (random split, seed 0; training = 20 epochs incl. per-epoch graph rebuild; device:", DEVICE, ") ==")
print(cost.round(3).to_string(index=False))

# ---- (2) DATA EFFICIENCY: same fractions for several models (5 splits each) ----
DE_MODELS = ["popularity", "xgboost", "multiplex_rgcn", "hgt", "hcg"]
de_rows = []
for fr in [0.2, 0.4, 0.6, 0.8, 1.0]:
    for i in range(CFG["N_DE"]):
        c = make_ctx("random", i, fr)
        for m in DE_MODELS:
            de_rows.append(dict(frac=fr, seed=i, model=m, **evaluate(c, fit_method(c, m)[0])))
    print(f"data fraction {fr} done")
    pd.DataFrame(de_rows).to_csv(f"{OUT}/data_efficiency_models.csv", index=False)
de2 = pd.DataFrame(de_rows)
for met in ("hard_auc", "mrr"):
    print(f"\n== data efficiency: {met} (mean over N_DE splits) ==")
    print(de2.pivot_table(index="frac", columns="model", values=met).round(3).to_string())

# ---- (3) CALIBRATION: Brier score and ECE on the test positives vs hard negatives ----
def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for k in range(bins):
        m = b == k
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e
CAL_MODELS = ["xgboost", "logreg", "multiplex_rgcn", "hetsage", "hgt", "gcn", "hcg"]
cal_rows = []
for kind in ("random", "temporal"):
    for i in range(CFG["N_CAL"]):
        c = make_ctx(kind, i)
        for m in CAL_MODELS:
            sc = fit_method(c, m)[0]; tab = m in ("xgboost", "logreg")
            for tag in ("hard", "rand"):
                s = np.r_[sc(c.te[:, 0], c.te[:, 1]), sc(c.neg["te_" + tag], c.te[:, 1])]
                p = s if tab else 1 / (1 + np.exp(-s)); y = np.r_[np.ones(len(c.te)), np.zeros(len(c.te))]
                cal_rows.append(dict(split=kind, seed=i, model=m, negs=tag, brier=brier_score_loss(y, p), ece=ece(p, y)))
    print(f"calibration {kind} done")
cal = pd.DataFrame(cal_rows); cal.to_csv(f"{OUT}/calibration.csv", index=False)
for kind in ("random", "temporal"):
    g = cal[(cal.split == kind) & (cal.negs == "hard")].groupby("model")[["brier", "ece"]].agg(["mean", "std"])
    print(f"\n== calibration, {kind}, hard negatives (lower is better) ==")
    print(pd.DataFrame({k: g[k]["mean"].map("{:.3f}".format) + " ± " + g[k]["std"].map("{:.3f}".format) for k in ["brier", "ece"]}).to_string())

# %% [markdown]
# ## 14. Figures (as in the paper)

# %%
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
FIG = os.path.join(OUT, "Figure"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
FOC, GREY, BLUE, ORNG = "#C0392B", "#9AA5B1", "#2F6DB5", "#E08E2B"
NM = {"popularity": "Popularity", "recurrence+popularity": "Recurrence + Popularity", "logreg": "Logistic Regression",
      "xgboost": "XGBoost", "mlp_features": "MLP (features only)", "gcn": "Homogeneous GCN", "multiplex_rgcn": "Multiplex R-GCN",
      "hetsage": "GraphSAGE (typed)", "hgt": "HGT", "han": "HAN", "tkg_lite": "RE-GCN-style (lite)",
      "hcg_dot": "HetRGNN + Dot Product", "hcg_norec": "GeoGraph-HCG w/o recurrence", "hcg": "GeoGraph-HCG"}
ORDER = [m for m in NM if m in METHODS]
RES = {"random": res_rand, "temporal": res_temp}
def ms(kind, met): return RES[kind].groupby("model")[met].agg(["mean", "std"])
def letter(ax, l, dx=-0.08, dy=1.07): ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

# Fig. 2 — overall comparison
fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12))
y = np.arange(len(ORDER))[::-1]
for k, (ax, (kind, met, ttl)) in enumerate(zip(axs, [("random", "hard_auc", "Random split"), ("temporal", "hard_auc", "Temporal split"),
                                                    ("random", "mrr", "Random split"), ("temporal", "mrr", "Temporal split")])):
    s = ms(kind, met).reindex(ORDER)
    for yi, m in zip(y, ORDER):
        c = FOC if m == "hcg" else GREY
        ax.errorbar(s.loc[m, "mean"], yi, xerr=s.loc[m, "std"], fmt="o", ms=4, color=c, elinewidth=1)
    ax.axvline(s.loc["hcg", "mean"], color=FOC, lw=0.6, ls=":")
    ax.set_title(ttl, loc="center"); ax.set_xlabel("ROC-AUC (hard neg.)" if met == "hard_auc" else "MRR (filtered)")
    ax.margins(x=0.08); ax.xaxis.set_major_locator(MaxNLocator(3)); letter(ax, "abcd"[k], -0.06)
axs[0].set_yticks(y); axs[0].set_yticklabels([NM[m] for m in ORDER]); axs[0].get_yticklabels()[ORDER.index("hcg")].set_color(FOC)
fig.savefig(f"{FIG}/Fig2.png"); plt.close(fig)

# Fig. 3 — ablations
groups = [(["hcg_dot", "hcg"], ["Dot product", "MLP"], "Decoder"),
          (["gcn", "multiplex_rgcn", "hetsage", "hgt", "han", "hcg"], ["GCN", "Multiplex\nR-GCN", "Typed\nSAGE", "HGT", "HAN", "HCG"], "Graph formulation"),
          (["hcg_norec", "hcg"], ["Without", "With"], "Recurrence edges")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[2, 6, 2], wspace=0.35))
for k, (ax, (mm, labs, ttl)) in enumerate(zip(axs, groups)):
    x = np.arange(len(mm))
    for kind, col, off in (("random", BLUE, -0.12), ("temporal", ORNG, 0.12)):
        s = ms(kind, "hard_auc").reindex(mm)
        ax.errorbar(x + off, s["mean"], yerr=s["std"], fmt="o", ms=4, color=col, elinewidth=1, label=kind.capitalize() + " split")
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_title(ttl); ax.set_xlim(-0.5, len(mm) - 0.5); ax.set_ylim(0.45, 0.78)
    letter(ax, "abc"[k], -0.3 if k != 1 else -0.1)
axs[0].set_ylabel("ROC-AUC (hard negatives)"); axs[1].legend(loc="lower left", ncol=2)
fig.savefig(f"{FIG}/Fig3.png"); plt.close(fig)

# Fig. 4 — training curve (one random split)
h = pd.DataFrame(hist_rand["hcg"]); fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(h.epoch, h.train_loss, label="train"); ax.plot(h.epoch, h.val_loss, label="validation")
ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss"); ax.legend(); fig.savefig(f"{FIG}/Fig4Loss.png"); plt.close(fig)

# Fig. 6 — per-split stability on the temporal split
d = res_temp[res_temp.model != "recurrence+popularity"]; med = d.groupby("model").hard_auc.median().sort_values()
fig, ax = plt.subplots(figsize=(7.2, 2.9)); rng_ = np.random.default_rng(0)
for i, m in enumerate(med.index):
    v = d[d.model == m].hard_auc.values; c = FOC if m == "hcg" else GREY
    ax.scatter(i + rng_.uniform(-0.15, 0.15, len(v)), v, s=9, color=c, alpha=0.7, lw=0)
    ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="k", lw=1.5)
ax.set_xticks(range(len(med))); ax.set_xticklabels([NM[m] for m in med.index], rotation=40, ha="right")
ax.get_xticklabels()[list(med.index).index("hcg")].set_color(FOC)
ax.set_ylabel("ROC-AUC (hard negatives)"); ax.set_title(f"Test ROC-AUC on each of {CFG['N_SPLITS']} temporal splits")
fig.savefig(f"{FIG}/Fig6 (Performance Stability Across Five Random Seeds).png"); plt.close(fig)

# Fig. 7 (robustness) — data efficiency, actor history, random vs temporal
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.1, 1.15]))
cols = {"hcg": FOC, "xgboost": BLUE, "multiplex_rgcn": "#6A9F58", "hgt": "#8E6BB0", "popularity": GREY}
short = {"hcg": "HCG", "xgboost": "XGBoost", "multiplex_rgcn": "Multiplex", "hgt": "HGT", "popularity": "Popularity"}
ax = axs[0]
for m, c in cols.items():
    g = de2[de2.model == m].groupby("frac").hard_auc.mean()
    ax.plot(g.index * 100, g.values, "-o", ms=3, color=c, lw=1.6 if m == "hcg" else 1, label=short[m])
ax.set_xlabel("Training edges kept (%)"); ax.set_ylabel("ROC-AUC (hard negatives)"); ax.set_title("Reduced observations")
ax.set_xticks([20, 60, 100]); ax.set_ylim(0.5, 0.86); ax.legend(loc="upper center", ncol=2, fontsize=7, handlelength=1)
ax = axs[1]; eh = pd.read_csv(f"{OUT}/error_by_history.csv"); w = 0.28; pos = [0, 1, 3, 4]
for j, (m, c, lab) in enumerate([("hcg", FOC, "HCG"), ("xgboost", BLUE, "XGBoost"), ("popularity", GREY, "Popularity")]):
    v = []
    for kind in ("random", "temporal"):
        r = eh[eh.split == kind].set_index("history"); v += [r.loc["has history", f"pair_hard_{m}"], r.loc["cold-start", f"pair_hard_{m}"]]
    ax.bar(np.array(pos) + (j - 1) * w, v, w, color=c, label=lab)
ax.axhline(0.5, color="k", lw=0.6, ls="--"); ax.set_xticks(pos); ax.set_xticklabels(["Hist.", "Cold", "Hist.", "Cold"])
ax.text(0.5, -0.2, "Random", ha="center", transform=ax.get_xaxis_transform(), fontsize=7)
ax.text(3.5, -0.2, "Temporal", ha="center", transform=ax.get_xaxis_transform(), fontsize=7)
ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_ylabel("Pairwise AUC (hard negatives)"); ax.set_title("Actor history")
ax.legend(loc="upper center", ncol=3, fontsize=7, handlelength=0.8, columnspacing=0.5)
ax = axs[2]; M3 = ["popularity", "logreg", "xgboost", "mlp_features", "gcn", "multiplex_rgcn", "hetsage", "hgt", "han", "hcg"]
L3 = ["Popularity", "LogReg", "XGBoost", "MLP", "GCN", "Multiplex", "Typed SAGE", "HGT", "HAN", "HCG"]
yy = np.arange(len(M3))[::-1]; ra, te_ = ms("random", "hard_auc"), ms("temporal", "hard_auc")
for yi, m in zip(yy, M3):
    ax.plot([te_.loc[m, "mean"], ra.loc[m, "mean"]], [yi, yi], color=FOC if m == "hcg" else GREY, lw=1)
    ax.scatter(ra.loc[m, "mean"], yi, s=14, color=BLUE, zorder=3); ax.scatter(te_.loc[m, "mean"], yi, s=14, color=ORNG, zorder=3)
ax.scatter([], [], s=14, color=BLUE, label="Random"); ax.scatter([], [], s=14, color=ORNG, label="Temporal")
ax.set_yticks(yy); ax.set_yticklabels(L3); ax.get_yticklabels()[-1].set_color(FOC); ax.legend(loc="lower left", fontsize=7)
ax.set_xlabel("ROC-AUC (hard negatives)"); ax.set_title("Random vs. temporal")
for i, a in enumerate(axs): letter(a, "abc"[i], -0.25 if i < 2 else -0.45, 1.02)
fig.savefig(f"{FIG}/Fig7.png"); plt.close(fig)
print(sorted(os.listdir(FIG)))
