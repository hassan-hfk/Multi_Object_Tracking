"""
bench_patterns.py: the batch 1 report's ID-change patterns (analysis events3.py
+ taxo.py, logic unchanged; only the inputs are passed in instead of loaded).

Every change of a GT player's predicted ID is one row. `lasting` = the new ID
holds at least 1 s (new_len >= 25 frames) and is not a flicker (the old ID does
not come back within 1 s): the "lasting breaks" the batch 1 report counts.
Patterns (column `pattern`):
  P1 left the picture and came back      ctx A_left_view
  P2 contact + missed / merged / extra    ctx B_contact, det != clean detections
  P3 contact, boxes fine, wrong person    ctx B_contact, det == clean detections (or perfect boxes)
  open play                               ctx C_open_play
"""
import numpy as np, pandas as pd
import bench_eval as E
from bench_common import iou_matrix
PERSON=(0,1,2)

def ioa(a,b):
    b=np.asarray(b,float).reshape(-1,4)
    ix=np.clip(np.minimum(a[2],b[:,2])-np.maximum(a[0],b[:,0]),0,None)*np.clip(np.minimum(a[3],b[:,3])-np.maximum(a[1],b[:,1]),0,None)
    return ix/max((a[2]-a[0])*(a[3]-a[1]),1e-9)

def rel(i1,i2):
    if i2 is None: return None
    if 'referee' in (i1['role'],i2['role']): return 'referee'
    if i1['side']>=0 and i1['side']==i2['side']: return 'same_team'
    if i1['side']>=0 and i2['side']>=0: return 'other_team'
    return 'unknown'

def det_state(f, gid, gt_by, dets, min_conf=0.1):
    """How the detector saw GT gid in frame f: 'ok','dup','merged','miss','lowconf','absent'"""
    r=gt_by[f].get(gid)
    if r is None: return 'absent', None
    if dets is None: return 'ok', None
    d=dets[f]; d=d[d[:,4]>=min_conf] if len(d) else d
    others={o:v for o,v in gt_by[f].items() if o!=gid}
    if len(d)==0: return 'miss', None
    S=iou_matrix(r[None,2:6],d[:,:4])[0]
    # which GT is each det best for
    if others:
        ob=np.array([v[2:6] for v in others.values()]); oid=list(others.keys())
        So=iou_matrix(d[:,:4],ob)
        best_other=So.max(1)
    else:
        best_other=np.zeros(len(d))
    mine=(S>=0.5)&(S>=best_other)
    if mine.sum()>=2: return 'dup', None
    if mine.sum()==1:
        j=np.where(mine)[0][0]
        return ('ok' if d[j,4]>=0.25 else 'lowconf'), None
    # no det of its own: merged into another person's box?
    cov=ioa(r[2:6],d[:,:4])
    for j in np.where(cov>=0.6)[0]:
        if others:
            oc=np.array([ioa(v[2:6],d[j:j+1,:4])[0] for v in others.values()])
            k=int(np.argmax(oc))
            if oc[k]>=0.6:
                # union-like box (fits neither person well) vs the other player's own box covering a hidden player
                ious=iou_matrix(d[j:j+1,:4],np.array([v[2:6] for v in others.values()]+[r[2:6]]))[0]
                return ('merged' if ious.max()<0.6 else 'hidden'), oid[k]
    occ=0.0
    if others:
        occ=float(max(ioa(r[2:6],np.array([v[2:6]]))[0] for v in others.values()))
    return ('hidden' if occ>=0.5 else 'miss'), None

def analyse(clip, variant, P, dets, G, info, W=10, BLIP=25, track_buffer=30):
    """P: predictions after remove_distractors; dets: raw detections per frame or None (GT boxes)"""
    NF=len(G)
    seq,owner=E.match_sequences(G,P)
    gt_by=[{int(r[1]):r for r in gg if int(r[6]) in PERSON} for gg in G]
    pf={}
    pbox={}
    for i,p in enumerate(P):
        for r in p:
            pf.setdefault(int(r[0]),[]).append(i); pbox[(int(r[0]),i)]=r[1:5]
    born={k:min(v) for k,v in pf.items()}; died={k:max(v) for k,v in pf.items()}
    rows=[]
    for gid,s in seq.items():
        me=info.get(gid)
        if me is None or me['role'] not in ('player','goalkeeper','referee'): continue
        fr=sorted(s)
        segs=[]
        for f in fr:
            pid=s[f][0]
            if segs and segs[-1][0]==pid: segs[-1][2]=f; segs[-1][3]+=1
            else: segs.append([pid,f,f,1])
        gt_frames_g=[f for f in range(NF) if gid in gt_by[f]]
        last_gt=max(gt_frames_g)
        for k in range(1,len(segs)):
            A,_,a,_=segs[k-1]; B,b,bend,blen=segs[k]
            nxt=segs[k+1] if k+1<len(segs) else None
            prv=segs[k-2] if k>=2 else None
            blip_out = nxt is not None and nxt[0]==A and nxt[1]-b<=BLIP
            blip_back= prv is not None and prv[0]==B and (a-segs[k-1][1]+1)<=BLIP
            gap=b-a-1
            states=[det_state(f,gid,gt_by,dets) for f in range(a+1,b)]
            st=[x[0] for x in states]
            n_abs=st.count('absent'); n_miss=st.count('miss'); n_hid=st.count('hidden'); n_mer=st.count('merged'); n_low=st.count('lowconf'); n_dup=st.count('dup')
            # look-back window states (detector) before the change, for transfers
            win=[det_state(f,gid,gt_by,dets) for f in range(max(0,a-W),min(NF-1,b+W)+1)]
            ws=[x[0] for x in win]
            merged_with=[x[1] for x in win if x[0]=='merged']
            # who had B before / where A went
            took=None
            for f in range(b-1,max(-1,b-50),-1):
                o=owner.get(B,{}).get(f)
                if o is not None and o!=gid: took=o; break
            went=None
            for f in range(b,min(NF,b+50)):
                o=owner.get(A,{}).get(f)
                if o is not None and o!=gid: went=o; break
            A_alive=any(abs(f-b)<=5 for f in pf.get(A,[]))
            def owns(f,pid):
                if (f,pid) not in pbox or gid not in gt_by[f]: return False
                bx=pbox[(f,pid)][None]
                s_me=iou_matrix(gt_by[f][gid][None,2:6],bx)[0,0]
                oth=[v[2:6] for o,v in gt_by[f].items() if o!=gid]
                s_o=iou_matrix(bx,np.array(oth)).max() if oth else 0.0
                return s_me>=0.5 and s_me>=s_o
            A_on_g_at_b = owns(b,A) or (b-1>=0 and owns(b-1,B) and owns(b-1,A))
            B_fresh = born.get(B,10**9)>=a-1
            # contact partner: max IoU other GT in window
            best=(0.0,None)
            for f in range(max(0,a-W),min(NF-1,b+W)+1):
                r=gt_by[f].get(gid)
                if r is None: continue
                for oid,o in gt_by[f].items():
                    if oid==gid: continue
                    S=iou_matrix(r[None,2:6],o[None,2:6])[0,0]
                    if S>best[0]: best=(float(S),oid)
            partner = took if took is not None else (went if went is not None else best[1])
            kind=('swap' if took is not None and went==took else 'id_taken' if took is not None
                  else 'id_switch' if A_alive else 'new_id')
            # ---------- decision tree ----------
            if n_abs>0:
                cat='left_view'; sub='re-entry after %s frames out of picture'%n_abs
            elif B>=100000 or (variant.endswith('fix_v2') and False):
                cat='hindsight_split'; sub='new id created by the hindsight split'
            elif A_on_g_at_b or n_dup>0 or 'dup' in ws[max(0,W-2):W+gap+3]:
                cat='twin_box'; sub='two boxes on one player'
            elif took is not None or (went is not None and B_fresh):
                # identity moved between two people
                if 'merged' in ws: sub='merged box (one box for two players)'
                elif 'hidden' in ws or 'miss' in ws: sub='player hidden/undetected during contact'
                else: sub='both detected, association picked wrong'
                cat='transfer'
            else:
                # fragmentation while in view (B fresh, A ended or abandoned)
                if gap==0: cat='fragment'; sub='instant restart (no gap)'
                elif (n_miss+n_hid+n_mer)==0: cat='fragment'; sub='detected every frame but not re-associated'
                elif gap>track_buffer and (n_miss+n_hid+n_mer)>track_buffer: cat='fragment'; sub='long detection loss (> buffer)'
                else: cat='fragment'; sub='short detection loss, not re-associated'
            pi=info.get(partner) if partner is not None else None
            gb=gt_by[b].get(gid)
            rows.append(dict(clip=clip,variant=variant,gt_id=gid,role=me['role'],side=me['side'],jersey=me.get('jersey',''),
                frame=b,last_old=a,gap=gap,A=A,B=B,new_len=blen, persists_to_end=(bend>=last_gt-5 and k==len(segs)-1),
                blip=bool(blip_out or blip_back),blip_out=bool(blip_out),blip_back=bool(blip_back),
                kind=kind,cat=cat,sub=sub,took_from=took,old_went=went,partner=partner,partner_rel=rel(me,pi),
                contact_iou=round(best[0],3),n_absent=n_abs,n_miss=n_miss,n_hidden=n_hid,n_merged=n_mer,n_lowconf=n_low,n_dup=n_dup,
                win_merged=ws.count('merged'),win_hidden=ws.count('hidden'),win_miss=ws.count('miss'),win_dup=ws.count('dup'),
                box_h=None if gb is None else float(gb[5]-gb[3]),
                cx=None if gb is None else float((gb[2]+gb[4])/2), cy=None if gb is None else float(gb[5])))
    return pd.DataFrame(rows)


def taxo(d):
    d=d.copy()
    ctx=np.where(d.n_absent>0,'A_left_view',np.where(d.contact_iou>=0.1,'B_contact','C_open_play'))
    d['ctx']=ctx
    d['outcome']=np.where(d.kind.isin(['swap','id_taken']),'took_neighbour_id',np.where(d.kind=='id_switch','got_new_id_old_id_lives_on','got_new_id_old_id_ended'))
    ev=[]
    for _,r in d.iterrows():
        if r.ctx=='A_left_view': ev.append('-'); continue
        if r.variant.startswith('gtboxes'): ev.append('perfect boxes'); continue
        if r.win_merged>0: ev.append('merged box')
        elif r.win_hidden+r.win_miss>0: ev.append('missed detection')
        elif r.win_dup>0: ev.append('extra/partial box')
        else: ev.append('clean detections')
    d['det']=ev
    return d


PATTERN = {"A_left_view": "P1 left picture, came back", "C_open_play": "open play"}


def patterns(d):
    """taxo + lasting flag + pattern label (as in the batch 1 report table)."""
    if d is None or not len(d):
        return d
    d = taxo(d)
    d["lasting"] = (~d["blip"]) & (d["new_len"] >= 25)
    def lab(r):
        if r.ctx in PATTERN:
            return PATTERN[r.ctx]
        if r.det in ("clean detections", "perfect boxes"):
            return "P3 contact, boxes fine"
        return "P2 contact: " + r.det
    d["pattern"] = [lab(r) for r in d.itertuples()]
    return d