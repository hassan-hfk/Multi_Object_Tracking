"""
bench_link.py: the batch 1 analysis methods, ported for the v2 benchmark.

  * PRTreID features inside BoT-SORT (batch 1 `prt_ag`): prt_feats() looks up
    the recorded PRTreID embedding of every detection; run_tracker() is the
    analysis replay (rep.run) plus the camera-cut reset (tracks cleared at a
    cut, ID counter kept, the same as fix_v2's A3).
  * Global tracklet linker v1 (batch 1 `linker.py`, copied unchanged): cut
    tracks after every contact episode (IoU >= cut_iou), then greedily join
    pieces with the closest mean PRTreID embedding (cosine distance < tau)
    under hard rules: no time overlap, referee never joins a non-referee,
    implied pitch speed <= vmax (or an image-space bound when there is no
    homography).
  * Linker v2 (NEW, NOT TESTED ON REAL DATA, NOT TUNED): v1 plus a team rule
    (two player pieces whose kit-team votes disagree are never joined) and a
    motion term at short gaps (pieces that meet within MOTION_GAP_S get a
    penalty of up to W_MOTION when the pitch jump is large for the time gap,
    so continuity wins between two similar-looking candidates).

Functions marked "verbatim" are byte-for-byte the analysis code that produced
the batch 1 reference numbers (64.2 HOTA / 82.8 IDF1); keep them that way.
"""
import contextlib
import io

import cv2
import numpy as np

from bench_common import box_key, iou_matrix

# batch 1 settings (chosen on these 20 clips with a 2-fold held-out check; do not retune here)
PRT_TRACKER = {"appearance_thresh": 0.25, "proximity_thresh": 0.2}
LINK_V1 = {"cut": 0.3, "tau": 0.3, "vmax": 9.0, "min_emb": 1}
MIN_CONF = 0.35            # the app's PERSON_MIN_CONF (rows below it are not output)
# linker v2 extras (new, untuned)
W_MOTION = 0.10
MOTION_GAP_S = 1.0
TEAM_MIN_VOTES = 3
TEAM_MIN_SHARE = 0.6


# ── tracker (analysis rep.make / rep.run + cut reset) ────────────────────────
def make_cfg(yaml_path, **over):
    from ultralytics.utils import YAML, IterableSimpleNamespace
    cfg = dict(YAML.load(yaml_path))
    cfg.update(over)
    ns = IterableSimpleNamespace(**cfg)
    ns.device = "cpu"
    return ns


def prt_feats(box_index, box_emb, box_ok, D):
    """verbatim (exp.prt_feats): unit PRTreID embedding per detection, zeros when none."""
    E_ = box_emb
    ok = box_ok
    out = []
    for i, d in enumerate(D):
        f = np.zeros((len(d), E_.shape[1]), np.float32)
        for k, r in enumerate(d):
            j = box_index.get(box_key(i, r[:4]))
            if j is not None and ok[j]:
                v = E_[j]
                f[k] = v / (np.linalg.norm(v) + 1e-9)
        out.append(f)
    return out


def run_tracker(ns, D, F, gmc, img_shape, cuts=()):
    """rep.run (analysis replay), plus a tracker reset at camera cuts that keeps
    the ID counter. Rows [x1 y1 x2 y2 id conf cls det_idx], boxes clipped."""
    import bench_replay as RP
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import BaseTrack
    from ultralytics.trackers.track import TRACKER_MAP
    Hh, W = img_shape
    cls = TRACKER_MAP[ns.tracker_type]
    with contextlib.redirect_stdout(io.StringIO()):
        tr = cls(args=ns)
    if hasattr(tr, "gmc"):
        if getattr(ns, "gmc_method", "none") in (None, "none"):
            tr.gmc.method = None
        else:
            tr.gmc = RP.ReplayGMC(gmc)
    cut_set = set(int(c) for c in cuts)
    outs = []
    for i, d in enumerate(D):
        if i in cut_set and i > 0:
            count = BaseTrack._count
            ids = getattr(tr, "_ids", None)
            tr.reset()
            if ids is not None:
                tr._ids = ids
            BaseTrack._count = count
        if hasattr(tr, "gmc") and isinstance(tr.gmc, RP.ReplayGMC):
            tr.gmc.i = i
        d = np.asarray(d, np.float32).reshape(-1, 6)
        f = F[i] if F is not None and len(d) else None
        with contextlib.redirect_stdout(io.StringIO()):
            o = tr.update(Boxes(d, (Hh, W)), RP.DUMMY_IMG, feats=f)
        o = np.asarray(o, np.float64).reshape(-1, 8) if len(o) else np.zeros((0, 8))
        if len(o):
            o[:, [0, 2]] = o[:, [0, 2]].clip(0, W)
            o[:, [1, 3]] = o[:, [1, 3]].clip(0, Hh)
        outs.append(o)
    return outs


def to_preds(outs, min_conf=MIN_CONF):
    """verbatim (rep.to_preds): tracker rows -> eval rows [id x1 y1 x2 y2 kind team conf]"""
    P = []
    for o in outs:
        o = o[(o[:, 4] >= 0) & (o[:, 5] >= min_conf)] if len(o) else o
        P.append(np.column_stack([o[:, 4], o[:, 0], o[:, 1], o[:, 2], o[:, 3], o[:, 6], -np.ones(len(o)), o[:, 5]]) if len(o) else np.zeros((0, 8)))
    return P


# ── linker v1 (linker.py, verbatim) ──────────────────────────────────────────
def build(outs, rec, D, idx, min_conf=0.35):
    """outs: tracker rows [x1 y1 x2 y2 id conf cls det_idx]; returns per-row table"""
    E_=rec['box_emb']; ok=rec['box_ok']; H=rec['H']; fresh=rec['fresh']
    rows=[]
    for i,o in enumerate(outs):
        if not len(o): continue
        o=o[(o[:,4]>=0)&(o[:,5]>=min_conf)]
        if not len(o): continue
        S=iou_matrix(o[:,:4],o[:,:4]); np.fill_diagonal(S,0)
        crowd=S.max(1) if len(o)>1 else np.zeros(len(o))
        pts=np.stack([(o[:,0]+o[:,2])/2,o[:,3]],1).astype(np.float32)[:,None]
        pp=cv2.perspectiveTransform(pts,H[i].astype(np.float64)).reshape(-1,2) if fresh[i] else np.full((len(o),2),np.nan)
        for k,r in enumerate(o):
            di=int(r[7]); e=None
            if 0<=di<len(D[i]):
                j=idx.get(box_key(i,D[i][di][:4]))
                if j is not None and ok[j]: e=E_[j]
            rows.append((i,int(r[4]),r[:4].copy(),int(r[6]),float(r[5]),crowd[k],pp[k],e))
    return rows

def pieces(rows, cut_iou=None, min_len=1):
    """group rows by track id; optionally cut each track after every contact episode."""
    by={}
    for r in rows: by.setdefault(r[1],[]).append(r)
    P=[]
    for tid,rs in by.items():
        rs.sort(key=lambda r:r[0])
        cur=[]; in_c=False
        for r in rs:
            c = cut_iou is not None and r[5]>=cut_iou
            if in_c and not c and cur:
                P.append((tid,cur)); cur=[]
            cur.append(r); in_c=c
        if cur: P.append((tid,cur))
    return P

class Cl:
    __slots__=('members','frames','emb','n_emb','role','start','end','ends')
def make_clusters(P, clean_iou=0.1):
    C=[]
    for tid,rs in P:
        c=Cl(); c.members=[(tid,rs[0][0],rs[-1][0])]
        c.frames=set(r[0] for r in rs)
        es=[r[7] for r in rs if r[7] is not None and r[5]<clean_iou]
        if not es: es=[r[7] for r in rs if r[7] is not None]
        if es:
            m=np.mean([e/np.linalg.norm(e) for e in es],0); c.emb=m/np.linalg.norm(m); c.n_emb=len(es)
        else: c.emb=None; c.n_emb=0
        roles=[r[3] for r in rs]; c.role=max(set(roles),key=roles.count)
        c.start=rs[0][0]; c.end=rs[-1][0]
        # endpoint info: list of (frame, pitch pos, box) for every piece's first and last row
        c.ends=[(rs[0][0],rs[0][6],rs[0][2],'s'),(rs[-1][0],rs[-1][6],rs[-1][2],'e')]
        C.append(c)
    return C

def feasible(a,b,vmax,fps,overlap_tol=0):
    if len(a.frames & b.frames)>overlap_tol: return False
    ra,rb=a.role==2,b.role==2
    if ra!=rb: return False
    # junctions: sort all ends of both, check consecutive end->start between different clusters
    ev=[(f,p,bx,t,0) for f,p,bx,t in a.ends]+[(f,p,bx,t,1) for f,p,bx,t in b.ends]
    ev.sort(key=lambda x:(x[0],x[3]=='s'))
    last={0:None,1:None}
    prev=None
    for e in ev:
        if prev is not None and prev[3]=='e' and e[3]=='s' and prev[4]!=e[4]:
            dt=max(e[0]-prev[0],1)/fps
            if not (np.any(np.isnan(prev[1])) or np.any(np.isnan(e[1]))):
                d=float(np.hypot(*(prev[1]-e[1])))
                if d>vmax*dt+2.0: return False
            else:
                h=max(prev[2][3]-prev[2][1],20)
                d=np.hypot((prev[2][0]+prev[2][2]-e[2][0]-e[2][2])/2,prev[2][3]-e[2][3])/h
                if d>3.0*dt+1.5: return False
        prev=e
    return True

def merge(a,b):
    c=Cl(); c.members=a.members+b.members; c.frames=a.frames|b.frames
    if a.emb is None: c.emb,c.n_emb=b.emb,b.n_emb
    elif b.emb is None: c.emb,c.n_emb=a.emb,a.n_emb
    else:
        m=a.emb*a.n_emb+b.emb*b.n_emb; c.emb=m/np.linalg.norm(m); c.n_emb=a.n_emb+b.n_emb
    c.role=a.role if len(a.frames)>=len(b.frames) else b.role
    c.start=min(a.start,b.start); c.end=max(a.end,b.end); c.ends=a.ends+b.ends
    return c

def link(C, tau=0.25, vmax=9.0, fps=25.0, min_emb=3, max_gap=None):
    C=list(C)
    while True:
        best=(tau,None,None)
        embs=[c.emb if (c.emb is not None and c.n_emb>=min_emb) else None for c in C]
        ok=[i for i,e in enumerate(embs) if e is not None]
        if len(ok)<2: break
        M=np.stack([embs[i] for i in ok]); D=1-M@M.T
        order=np.argsort(D,axis=None)
        found=False
        for flat in order:
            x,y=divmod(int(flat),len(ok))
            if x>=y: continue
            d=D[x,y]
            if d>=tau: break
            a,b=C[ok[x]],C[ok[y]]
            if max_gap is not None:
                gap=max(a.start,b.start)-min(a.end,b.end)
                if gap>max_gap: continue
            if feasible(a,b,vmax,fps):
                i,j=ok[x],ok[y]
                m=merge(a,b); C=[c for k,c in enumerate(C) if k not in (i,j)]+[m]
                found=True; break
        if not found: break
    return C

def relabel(outs, C, min_conf=0.35):
    lab={}
    for n,c in enumerate(C):
        for tid,s,e in c.members: lab[(tid,s,e)]=n+1
    # map each (tid, frame) to label through piece ranges
    rng={}
    for (tid,s,e),l in lab.items(): rng.setdefault(tid,[]).append((s,e,l))
    P=[]
    for i,o in enumerate(outs):
        if not len(o): P.append(np.zeros((0,8))); continue
        o=o[(o[:,4]>=0)&(o[:,5]>=min_conf)]
        ids=[]
        for r in o:
            tid=int(r[4]); l=None
            for s,e,ll in rng.get(tid,[]):
                if s<=i<=e: l=ll; break
            ids.append(l if l is not None else 900000+tid)
        P.append(np.column_stack([ids,o[:,0],o[:,1],o[:,2],o[:,3],o[:,6],-np.ones(len(o)),o[:,5]]) if len(o) else np.zeros((0,8)))
    return P


def emb_index_of(box):
    """linker.emb_index on the recording's box table"""
    idx = {}
    for j in range(len(box)):
        idx[box_key(int(box[j, 0]), box[j, 1:5])] = j
    return idx


def link_v1(outs, rec, D, idx, fps):
    """The batch 1 candidate: cut 0.3, tau 0.3, min_emb 1, vmax 9 (lexp.getP 'link')."""
    rows = build(outs, rec, D, idx)
    C = make_clusters(pieces(rows, cut_iou=LINK_V1["cut"]))
    C = link(C, tau=LINK_V1["tau"], vmax=LINK_V1["vmax"], fps=fps, min_emb=LINK_V1["min_emb"])
    return relabel(outs, C), {"n_rows": len(rows), "n_clusters": len(C)}


# ── linker v2 (NEW: team rule + motion at short gaps; untested, untuned) ─────
class Cl2(Cl):
    __slots__ = ('tv',)          # team votes {0: n, 1: n} from player rows


def _team(c):
    n = sum(c.tv.values())
    if n < TEAM_MIN_VOTES:
        return None
    t, k = max(c.tv.items(), key=lambda x: x[1])
    return t if k / n >= TEAM_MIN_SHARE else None


def _make_clusters2(P, row_team, clean_iou=0.1):
    C = []
    for c0, (tid, rs) in zip(make_clusters(P, clean_iou), P):
        c = Cl2()
        for s in Cl.__slots__:
            setattr(c, s, getattr(c0, s))
        tv = {}
        for r in rs:
            t = row_team.get((r[0], r[1]))
            if t is not None and r[3] == 1:
                tv[t] = tv.get(t, 0) + 1
        c.tv = tv
        C.append(c)
    return C


def _merge2(a, b):
    m = merge(a, b)
    c = Cl2()
    for s in Cl.__slots__:
        setattr(c, s, getattr(m, s))
    c.tv = {k: a.tv.get(k, 0) + b.tv.get(k, 0) for k in set(a.tv) | set(b.tv)}
    return c


def _feasible2(a, b, vmax, fps):
    if not feasible(a, b, vmax, fps):
        return False
    if a.role == 1 and b.role == 1:
        ta, tb = _team(a), _team(b)
        if ta is not None and tb is not None and ta != tb:
            return False
    return True


def _motion_pen(a, b, vmax, fps):
    """Largest short-gap pitch jump between a and b's pieces, as a share of what
    vmax allows (0 = smooth, 1 = at the limit); 0 when no short-gap junction."""
    ev = [(f, p, t, 0) for f, p, _bx, t in a.ends] + [(f, p, t, 1) for f, p, _bx, t in b.ends]
    ev.sort(key=lambda x: (x[0], x[2] == 's'))
    pen, prev = 0.0, None
    gmax = MOTION_GAP_S * fps
    for e in ev:
        if prev is not None and prev[2] == 'e' and e[2] == 's' and prev[3] != e[3] \
                and e[0] - prev[0] <= gmax \
                and not (np.any(np.isnan(prev[1])) or np.any(np.isnan(e[1]))):
            dt = max(e[0] - prev[0], 1) / fps
            d = float(np.hypot(*(prev[1] - e[1])))
            pen = max(pen, min(1.0, d / (vmax * dt + 2.0)))
        prev = e
    return pen


def link2(C, tau, vmax, fps, min_emb):
    """v1's greedy loop, but each step takes the feasible pair with the lowest
    appearance distance + motion penalty. The penalty is >= 0, so pairs are
    scanned in order of appearance distance and the scan stops as soon as the
    next distance is above the best adjusted cost found (exact, and cheap)."""
    import heapq
    C = list(C)
    while True:
        embs = [c.emb if (c.emb is not None and c.n_emb >= min_emb) else None for c in C]
        ok = [i for i, e in enumerate(embs) if e is not None]
        if len(ok) < 2:
            break
        M = np.stack([embs[i] for i in ok])
        D = 1 - M @ M.T
        xs, ys = np.where(np.triu(D < tau, 1))
        order = np.argsort(D[xs, ys], kind="stable")
        heap, k, found = [], 0, False
        while True:
            nxt = float(D[xs[order[k]], ys[order[k]]]) if k < len(order) else None
            if heap and (nxt is None or heap[0][0] <= nxt):
                adj, _d, x, y = heapq.heappop(heap)
                a, b = C[ok[x]], C[ok[y]]
                if _feasible2(a, b, vmax, fps):
                    i, j = ok[x], ok[y]
                    m = _merge2(a, b)
                    C = [c for kk, c in enumerate(C) if kk not in (i, j)] + [m]
                    found = True
                    break
                continue
            if nxt is None:
                break
            x, y = int(xs[order[k]]), int(ys[order[k]])
            k += 1
            adj = nxt + W_MOTION * _motion_pen(C[ok[x]], C[ok[y]], vmax, fps)
            if adj < tau:
                heapq.heappush(heap, (adj, nxt, x, y))
        if not found:
            break
    return C


def row_teams(rows, classify):
    """(frame, track id) -> kit cluster 0/1 for player rows with an embedding,
    from the clip's fitted team model (the app's ParityTeamAssigner._classify)."""
    keys, X = [], []
    for r in rows:
        if r[3] == 1 and r[7] is not None:
            keys.append((r[0], r[1]))
            X.append(np.asarray(r[7], np.float32))
    if not X:
        return {}
    lab = classify(np.stack(X))
    return {k: int(t) for k, t in zip(keys, lab)}


def link_v2(outs, rec, D, idx, fps, classify):
    rows = build(outs, rec, D, idx)
    teams = row_teams(rows, classify) if classify is not None else {}
    C = _make_clusters2(pieces(rows, cut_iou=LINK_V1["cut"]), teams)
    C = link2(C, tau=LINK_V1["tau"], vmax=LINK_V1["vmax"], fps=fps, min_emb=LINK_V1["min_emb"])
    return relabel(outs, C), {"n_rows": len(rows), "n_clusters": len(C), "n_team_rows": len(teams)}