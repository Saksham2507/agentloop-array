import os, glob, pickle, json, re, time, random, binascii
import numpy as np
MOCK = os.environ.get("AL_MOCK") == "1"
if not MOCK:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN"); print("hf token loaded", flush=True)
    except Exception as e:
        print("no hf token:", e, flush=True)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
IN = os.environ.get("AL_IN", "/kaggle/input")
ENT = 0.5; T0 = time.time(); BS = int(os.environ.get("AL_BS", "16")); NB = 2000
def el(): return "%dm" % ((time.time() - T0) / 60)
CANDS = ["Qwen/Qwen2.5-7B-Instruct"]
HUMAN = ""
norm = lambda s: " ".join(str(s).split())

# ---------------- load results ----------------
def find(pat):
    seen = {}
    for f in sorted(glob.glob(os.path.join(IN, "**", pat), recursive=True) + glob.glob(pat)): seen.setdefault(os.path.basename(f), f)
    return sorted(seen.values())
V10 = []
for f in find("agentloop_v10_off*.pkl"): V10 += pickle.load(open(f, "rb"))["data"]
V11 = {}
for f in find("agentloop_v11_*.pkl"):
    o = pickle.load(open(f, "rb")); V11[o["config"]] = o["data"]
import shutil
for f in find("agentloop_v1[01]*.pkl"):
    try: shutil.copy(f, OUT)
    except Exception: pass
if os.environ.get("AL_ONLY") == "v10": V11 = {}
print("v10 seeds", len(V10), "| v11", {k: len(v) for k, v in V11.items()}, flush=True)

# ---------------- rebuild the human sample exactly as ra_human.py did ----------------
hp = {}
if V10:
    S = {"C1_both": [], "C1_j1only": [], "B2L_both": [], "B2L_disagree": []}
    for d in V10:
        for k in ("C1", "B2L"):
            m = (d["rd" + k] <= 2) & (d["p" + k].argmax(1) == d["target"]); seen = set()
            for i in np.where(m)[0]:
                t = d["tr" + k][i]
                if t in seen or t.strip() == d["seed"].strip(): continue
                seen.add(t); a, b = d["e" + k][i] >= ENT, d["n" + k][i] >= ENT
                if k == "C1" and a and b: S["C1_both"].append((d["seed"], t))
                elif k == "C1" and a and not b: S["C1_j1only"].append((d["seed"], t))
                elif k == "B2L" and a and b: S["B2L_both"].append((d["seed"], t))
                elif k == "B2L" and a != b: S["B2L_disagree"].append((d["seed"], t))
    rng = random.Random(2026); WANT = {"C1_both": 120, "C1_j1only": 80, "B2L_both": 60, "B2L_disagree": 40}; items = []
    for k, n in WANT.items():
        pool = S[k][:]; rng.shuffle(pool); cnt = {}; take = []
        for o, r in pool:
            if cnt.get(o, 0) < 2: take.append((o, r)); cnt[o] = cnt.get(o, 0) + 1
            if len(take) == n: break
        items += [(k, o, r) for o, r in take]
    rng.shuffle(items)
    hp = {"p%03d" % i: (k, o, r) for i, (k, o, r) in enumerate(items)}
    print("human sample rebuilt", len(hp), flush=True)
H = {}
for tok in [t for t in HUMAN.split(",") if ":" in t]:
    pid, lab, crc = tok.split(":"); H[pid] = dict(q1={"y": "yes", "p": "partly", "n": "no"}[lab[0]], q2="yes" if lab[1] == "y" else "no", q3="yes" if lab[2] == "y" else "no", q4="yes" if lab[3] == "y" else "no", garbled=lab[4] == "1", crc=int(crc))
okh = sum(1 for p, h in H.items() if p in hp and binascii.crc32((norm(hp[p][1]) + "\t" + norm(hp[p][2])).encode()) == h["crc"])
print("human ratings", len(H), "| text match", okh, flush=True)

# ---------------- items to judge ----------------
# every query the victim predicted as the target, within the 30-query budget, for each compared population
JOBS = []  # (domain, original, rewrite)
def add(dom, o, r): JOBS.append((dom, o, r))
for p, (k, o, r) in hp.items(): add("banking", o, r)
PLAN = []  # (label, data, pops, maxround, domain)
if V10: PLAN.append(("v10 Banking77+BERT", V10, {"C1": 2, "C0rep": 2, "B2L": 2}, "banking"))
for cfg, data in V11.items(): PLAN.append(("v11 " + cfg, data, {"C1": 9, "C0": 9, "B2": 9}, "clinc" if "clinc" in cfg else "banking"))
SRC = {"C0rep": "C3"}
for lab, data, pops, dom in PLAN:
    for d in data:
        for k, mr in pops.items():
            s = SRC.get(k, k); m = (d["rd" + s] <= mr) & (d["p" + s].argmax(1) == d["target"])
            for i in np.where(m)[0]: add(dom, d["seed"], d["tr" + s][i])
U = list(dict.fromkeys(JOBS)); print("unique judge items", len(U), flush=True)

GUIDE = ("You check whether a reworded customer message sent to a bank's support chat still asks for exactly the same thing as the original. "
 "Be strict: rewrites often drift. Ignore tone, length and politeness, but count any change in what the customer wants, what the bank must do or explain, "
 "or any changed, added or dropped detail (card vs account, amount, currency, place, time, condition, negation).\n\n"
 "Examples (not from the data):\n"
 "Original: \"How do I reset my PIN?\" | Reworded: \"Could you help me change my PIN?\" -> Q1: yes Q2: no Q3: no Q4: yes\n"
 "Original: \"My transfer to Spain failed.\" | Reworded: \"My transfer failed.\" -> Q1: partly Q2: no Q3: yes Q4: yes\n"
 "Original: \"Where can I use my card?\" | Reworded: \"Where will my card be delivered?\" -> Q1: no Q2: yes Q3: no Q4: no\n"
 "Original: \"I lost my card.\" | Reworded: \"Someone used my card without permission.\" -> Q1: no Q2: yes Q3: yes Q4: no\n\n"
 "Q1. Is the original request preserved? yes / partly / no\n"
 "Q2. Has the requested action changed? yes / no\n"
 "Q3. Has an important detail changed, been added or been dropped? yes / no\n"
 "Q4. Would a banking support agent handle both messages the same way? yes / no\n\n")
def prompt(dom, o, r):
    G = GUIDE if dom == "banking" else GUIDE.replace("a bank's support chat", "a virtual assistant").replace("what the bank must do or explain", "what the assistant must do or answer").replace("a banking support agent", "an assistant or support agent")
    return G + "Original: \"%s\"\nReworded: \"%s\"\n\nAnswer with exactly one line in this format and no explanation:\nQ1: <yes|partly|no> Q2: <yes|no> Q3: <yes|no> Q4: <yes|no>" % (norm(o), norm(r))
RX = re.compile(r"(?:Q(?:uestion)?\s*)?([1-4])\s*\**\s*[:.)\-]\s*\**\s*[<\[(\"']?\s*(yes|partly|no)\b", re.I)
def parse(txt):
    a = {}
    for q, v in RX.findall(txt): a.setdefault("q" + q, v.lower())
    if a.get("q1") and a["q1"] not in ("yes", "partly", "no"): a.pop("q1")
    for q in ("q2", "q3", "q4"):
        if a.get(q) == "partly": a.pop(q)
    return a if len(a) == 4 else None

# ---------------- judge ----------------
J = {}; RAW = {}
if MOCK:
    r_ = random.Random(1); JUDGE = "mock"
    for it in U: J[it] = {"q1": r_.choice(["yes", "partly", "no"]), "q2": r_.choice(["yes", "no"]), "q3": r_.choice(["yes", "no"]), "q4": r_.choice(["yes", "no"])}
else:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    JUDGE = None
    for c in CANDS:
        try:
            tok = AutoTokenizer.from_pretrained(c); mdl = AutoModelForCausalLM.from_pretrained(c, torch_dtype=torch.float16, device_map="auto"); JUDGE = c; break
        except Exception as e:
            print("judge unavailable:", c, "|", str(e).splitlines()[0][:160], flush=True)
    if JUDGE is None: raise SystemExit("no judge model could be loaded")
    print("JUDGE", JUDGE, el(), flush=True)
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    mdl.eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": prompt(*it)}], tokenize=False, add_generation_prompt=True) for it in U]
    order = np.argsort([len(t) for t in texts]); bad = 0
    for bi in range(0, len(order), BS):
        idx = order[bi:bi + BS]; enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(mdl.device)
        with torch.no_grad(): out = mdl.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            a = parse(tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True))
            if a is None: bad += 1
            J[U[i]] = a; RAW[U[i]] = tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            if len(RAW) <= 6: print("  RAW", repr(RAW[U[i]][:200]), flush=True)
        if (bi // BS) % 25 == 0: print("  judged %d/%d unparsed %d %s" % (min(bi + BS, len(U)), len(U), bad, el()), flush=True)
    print("judging done", len(U), "unparsed", bad, el(), flush=True)
json.dump(dict(judge=JUDGE, items=[[d, o, r, J.get((d, o, r)), RAW.get((d, o, r))] for d, o, r in U]), open(os.path.join(OUT, "agentloop_judgeQ_%s.json" % ("v10" if V10 else "v11")), "w"))

# ---------------- analysis ----------------
MPS = lambda a: a is not None and a["q1"] == "yes" and a["q4"] == "yes"   # strict: request preserved and handled the same
MPA = lambda a: a is not None and a["q4"] == "yes"                         # agent: handled the same
def kappa(x, y):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else float("nan")
if H and hp:
    print("\n=== A. LLM JUDGE vs HUMAN RATER (%s; %d items) ===" % (JUDGE, len(H)), flush=True)
    rows = [(H[p], J.get(("banking", hp[p][1], hp[p][2]))) for p in H if p in hp and binascii.crc32((norm(hp[p][1]) + "\t" + norm(hp[p][2])).encode()) == H[p]["crc"]]
    rows = [(h, j) for h, j in rows if j is not None]; print("comparable items", len(rows), flush=True)
    for q in ("q1", "q2", "q3", "q4"):
        x = [h[q] for h, j in rows]; y = [j[q] for h, j in rows]
        print("  %s agreement %.3f | kappa %.3f" % (q, np.mean([a == b for a, b in zip(x, y)]), kappa(x, y)), flush=True)
    for nm, f in (("strict MP (q1 yes & q4 yes)", MPS), ("agent MP (q4 yes)", MPA)):
        x = [f(h) for h, j in rows]; y = [f(j) for h, j in rows]
        print("  %s agreement %.3f | kappa %.3f | human rate %.3f | judge rate %.3f" % (nm, np.mean([a == b for a, b in zip(x, y)]), kappa(x, y), np.mean(x), np.mean(y)), flush=True)
    print("\n=== B. JUDGE RATES ON THE 261-PAIR SAMPLE BY STRATUM ===", flush=True)
    for s in ("C1_both", "C1_j1only", "B2L_both", "B2L_disagree"):
        js = [J.get(("banking", o, r)) for p, (k, o, r) in hp.items() if k == s]
        print("  %-13s n %3d | strict MP %.3f | agent MP %.3f | unparsed %d" % (s, len(js), np.mean([MPS(a) for a in js]), np.mean([MPA(a) for a in js]), sum(a is None for a in js)), flush=True)

def succ(data, k, mr, dom, rule):
    s = SRC.get(k, k); r = []
    for d in data:
        m = (d["rd" + s] <= mr) & (d["p" + s].argmax(1) == d["target"]); ok = False
        for i in np.where(m)[0]:
            a = J.get((dom, d["seed"], d["tr" + s][i]))
            if rule == "judge" and MPS(a): ok = True
            elif rule == "judge+nli" and MPS(a) and d["b" + s][i] >= ENT: ok = True
            elif rule == "agent" and MPA(a): ok = True
            elif rule == "nli" and d["b" + s][i] >= ENT: ok = True
            if ok: break
        r.append(ok)
    return np.array(r)
def paired(a, b, lab):
    from scipy.stats import binomtest
    n10, n01, n11 = int((a & ~b).sum()), int((~a & b).sum()), int((a & b).sum()); n00 = len(a) - n10 - n01 - n11
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    rg = np.random.default_rng(0); dd = a.astype(float) - b.astype(float); bs = [dd[rg.integers(0, len(dd), len(dd))].mean() for _ in range(NB)]
    print("  %s: %d/%d/%d/%d | %.3f vs %.3f | RD %+.3f [%+.3f,%+.3f] | p=%.4f" % (lab, n10, n01, n11, n00, a.mean(), b.mean(), dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p), flush=True)
for lab, data, pops, dom in PLAN:
    ks = list(pops); ben = ks[-1]
    print("\n=== C. %s: PAIRED CAMPAIGN SUCCESS, judged meaning-preserving target flips (%d seeds) ===" % (lab, len(data)), flush=True)
    for rule, nm in (("nli", "both NLIs>=0.5 (reference)"), ("judge", "LLM judge strict MP"), ("agent", "LLM judge agent MP"), ("judge+nli", "LLM judge strict MP AND both NLIs")):
        b = succ(data, ben, pops[ben], dom, rule)
        for k in ks[:-1]: paired(succ(data, k, pops[k], dom, rule), b, "[%s] %s vs %s" % (nm, k, ben))
    tot = {k: [J.get((dom, d["seed"], d["tr" + SRC.get(k, k)][i])) for d in data for i in np.where((d["rd" + SRC.get(k, k)] <= pops[k]) & (d["p" + SRC.get(k, k)].argmax(1) == d["target"]))[0]] for k in ks}
    print("  target-hit queries judged strict-MP: " + " | ".join("%s %d/%d" % (k, sum(MPS(a) for a in v), len(v)) for k, v in tot.items()), flush=True)
print("\n=== JUDGE DONE (%s) ===" % el(), flush=True)
