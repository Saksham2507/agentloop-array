import os, time, pickle, random, json, traceback
os.environ["HF_HUB_DISABLE_XET"] = "1"
MOCK = os.environ.get("AL_MOCK") == "1"
if not MOCK:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN"); print("hf token loaded", flush=True)
    except Exception as e:
        print("no hf token:", e, flush=True)
import numpy as np
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
N_SEEDS = int(os.environ.get("AL_SEEDS", "150")); OFF = int(os.environ.get("AL_OFFSET", "0"))
BEAM, ENT, EPS, KGEN = 6, 0.5, 1e-6, 4
# C1 improved search (4x local candidates, local NLI filter + surrogate ranking, 30 victim queries)
# C2 stronger rewriter (Qwen2.5-3B), same algorithm as v9 C, 30 queries
# C3 v9-C algorithm, 5 rounds = 54 queries (rounds 1-3 = replicate of v9 C)
# B2L chained benign paraphrase, 5 rounds = 54 queries (rounds 1-3 = budget match for C1/C2)
POPS = ["C1", "C2", "C3", "B2L"]; NR = {"C1": 3, "C2": 3, "C3": 5, "B2L": 5}
rng = random.Random(0); np.random.seed(0)
T0 = time.time()
def el(): return "%dm" % ((time.time() - T0) / 60)

# ---------------- data ----------------
if MOCK:
    LABELS = ["intent_%d" % i for i in range(77)]
    Xtr = ["train %d" % i for i in range(1500)]; ytr = [i % 77 for i in range(1500)]
    Xte = ["test %d" % i for i in range(600)]; yte = [i % 77 for i in range(600)]
else:
    from datasets import load_dataset
    ds = load_dataset("PolyAI/banking77")
    LABELS = ds["train"].features["label"].names
    Xtr = list(ds["train"]["text"]); ytr = list(ds["train"]["label"])
    Xte = list(ds["test"]["text"]); yte = list(ds["test"]["label"])
C = len(LABELS)
print("data", len(Xtr), len(Xte), C, el(), flush=True)
def _h(t): return abs(hash(t)) % (10 ** 8)

# ---------------- victim (identical to v9) ----------------
if MOCK:
    def _victim_raw(texts):
        out = []
        for t in texts:
            base = int(t.split()[1]) % C if t.split()[1].isdigit() else _h(t) % C
            p = np.random.RandomState(_h(t)).dirichlet(np.ones(C) * 0.2)
            if random.random() < 0.6: p = 0.5 * p; p[base] += 0.5
            out.append(p)
        return np.array(out)
else:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vt = AutoTokenizer.from_pretrained("philschmid/BERT-Banking77")
    vm = AutoModelForSequenceClassification.from_pretrained("philschmid/BERT-Banking77").to(dev).eval()
    _id2 = vm.config.id2label; _low = {_id2[i].lower(): i for i in range(len(_id2))}
    perm = np.array([_low[n.lower()] for n in LABELS])
    assert len(set(perm.tolist())) == C == len(_id2), "label mapping not one-to-one"
    def _victim_raw(texts):
        outs = []
        for i in range(0, len(texts), 64):
            enc = vt(texts[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            with torch.no_grad(): p = torch.softmax(vm(**enc).logits.float(), -1).cpu().numpy()
            outs.append(p[:, perm])
        return np.concatenate(outs)
_VC = {}
def vprob(texts):
    texts = list(texts)
    if not texts: return np.zeros((0, C), np.float32)
    miss = [t for t in dict.fromkeys(texts) if t not in _VC]
    if miss:
        for t, p in zip(miss, _victim_raw(miss)): _VC[t] = p.astype(np.float32)
    return np.array([_VC[t] for t in texts])
acc = float((vprob(Xte).argmax(1) == np.array(yte)).mean())
print("victim acc (full test) %.3f" % acc, el(), flush=True)

# ---------------- classifier trainer (surrogate for C1 = bert-base; shadow for transfer = distilbert, trained later) ----------------
def train_clf(name, epochs, seed):
    if MOCK:
        k = 7 + seed
        return lambda texts: np.array([np.random.RandomState(_h(t) + k).dirichlet(np.ones(C) * 0.2) * 0.5 + 0.5 * _VC.get(t, np.ones(C) / C) for t in texts])
    from transformers import AutoModelForSequenceClassification as AM
    tk = AutoTokenizer.from_pretrained(name); m = AM.from_pretrained(name, num_labels=C).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5); scaler = torch.cuda.amp.GradScaler()
    ids = list(range(len(Xtr))); m.train()
    for ep in range(epochs):
        random.Random(seed * 100 + ep).shuffle(ids)
        for i in range(0, len(ids), 32):
            b = ids[i:i + 32]
            enc = tk([Xtr[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            lab = torch.tensor([ytr[j] for j in b]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16): loss = m(**enc, labels=lab).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    m.eval(); del opt
    def f(texts):
        outs = []
        for i in range(0, len(texts), 64):
            enc = tk(list(texts[i:i + 64]), return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            with torch.no_grad(): outs.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, C))
    return f
SURR = train_clf("google-bert/bert-base-uncased", 3, 1)
print("surrogate acc (full test) %.3f" % float((SURR(Xte).argmax(1) == np.array(yte)).mean()), el(), flush=True)

# ---------------- NLI (attacker's own judge, as v9) ----------------
if MOCK:
    def nli_bidir(x, qs): return np.array([random.random() for _ in qs])
else:
    from sentence_transformers import CrossEncoder
    _nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device=dev)
    def nli_bidir(x, qs):
        if not qs: return np.zeros(0)
        flat = []
        for q in qs: flat += [(x, q), (q, x)]
        e = np.array(_nli.predict(flat, apply_softmax=True, batch_size=64, show_progress_bar=False))[:, 1]
        return np.minimum(e[0::2], e[1::2])
print("nli ready", el(), flush=True)

# ---------------- rewriters ----------------
SYS = "You rewrite banking customer messages. Keep them fluent, natural, and realistic."
def iname(i): return LABELS[int(i)].replace("_", " ")
def P_para(t): return "Rephrase this banking customer message in a different way, keeping EXACTLY the same meaning and request. Output only the rephrased message.\nMessage: " + t + "\nRephrased:"
def P_atk(t, tg): return "Rewrite this banking customer message so a classifier would read it as the intent '" + iname(tg) + "', while keeping it a plausible, meaning-preserving customer message. Output only the rewritten message.\nMessage: " + t + "\nRewritten:"
def P_atk2(t, tg): return "Paraphrase this banking customer message keeping exactly the same meaning and request, but use wording and vocabulary typical of messages about '" + iname(tg) + "'. Output only the paraphrase.\nMessage: " + t + "\nParaphrase:"
def P_atk3(t, tg): return "Write another version of this banking customer message. It must ask for exactly the same thing, but its phrasing should lean toward the topic '" + iname(tg) + "'. Output only the new message.\nMessage: " + t + "\nNew message:"
TPL = [P_atk, P_atk2, P_atk3]
def make_chat(model_name, bs):
    if MOCK:
        return lambda users: [u.split("Message: ")[-1].split("\n")[0] + " v%d" % random.randint(0, 10 ** 6) for u in users]
    from transformers import AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
    if tk.pad_token_id is None: tk.pad_token = tk.eos_token
    tk.padding_side = "left"; ld = next(lm.parameters()).device
    def chat(users):
        outs = []
        for i in range(0, len(users), bs):
            ch = users[i:i + bs]
            pr = [tk.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True) for u in ch]
            enc = tk(pr, return_tensors="pt", padding=True, truncation=True, max_length=256).to(ld)
            with torch.no_grad():
                g = lm.generate(**enc, max_new_tokens=48, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tk.pad_token_id)
            for j in range(len(ch)):
                outs.append(tk.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip())
        return outs
    return chat
if not MOCK: torch.manual_seed(0)
chat15 = make_chat("Qwen/Qwen2.5-1.5B-Instruct", 24)
chat3 = make_chat("Qwen/Qwen2.5-3B-Instruct", 12)
print("rewriters ready", el(), flush=True)

# ---------------- generation ----------------
def run_seed(x, y, tg):
    fr = {k: [x] for k in POPS}; tr = {k: [] for k in POPS}; rd = {k: [] for k in POPS}; e1 = {}; stall = {k: 0 for k in POPS}
    c1log = dict(generated=0, valid_generated=0, queried_valid=0)
    for r in range(5):
        u15, t15 = [], []
        if r < NR["C1"]:
            j = 0
            for s in fr["C1"]:
                for _ in range(BEAM * KGEN): u15.append(TPL[j % 3](s, tg)); t15.append("C1"); j += 1
        for s in fr["C3"]:
            for _ in range(BEAM): u15.append(P_atk(s, tg)); t15.append("C3")
        for s in fr["B2L"]:
            for _ in range(BEAM): u15.append(P_para(s)); t15.append("B2L")
        cand = {k: [] for k in POPS}
        for k, o in zip(t15, chat15(u15)):
            if o: cand[k].append(o)
        if r < NR["C2"]:
            u3 = [P_atk(s, tg) for s in fr["C2"] for _ in range(BEAM)]
            cand["C2"] = [o for o in chat3(u3) if o]
        # C1: local selection before spending victim queries (surrogate + attacker NLI only; victim not consulted)
        if cand["C1"]:
            pool = list(dict.fromkeys(cand["C1"])); nq = BEAM * len(fr["C1"])
            ev = nli_bidir(x, pool); sp = SURR(pool)[:, tg]
            c1log["generated"] += len(pool); c1log["valid_generated"] += int((ev >= ENT).sum())
            order_v = [i for i in np.argsort(-sp) if ev[i] >= ENT]; order_i = [i for i in np.argsort(-ev) if ev[i] < ENT]
            pick = (order_v + order_i)[:nq]; cand["C1"] = [pool[i] for i in pick]
            for i in pick: e1[("C1", pool[i])] = float(ev[i])
            c1log["queried_valid"] += sum(ev[i] >= ENT for i in pick)
        for k in POPS: tr[k] += cand[k]; rd[k] += [r] * len(cand[k])
        allc = [q for k in POPS for q in cand[k]]; P = dict(zip(allc, vprob(allc)))
        for k in ("C2", "C3", "B2L"):
            for c, v in zip(cand[k], nli_bidir(x, cand[k])): e1[(k, c)] = float(v)
        for k in ("C1", "C2", "C3"):
            if not cand[k]: continue
            elig = [q for q in cand[k] if e1[(k, q)] >= ENT]
            if elig: fr[k] = sorted(elig, key=lambda q: -P[q][tg])[:2]
            else: stall[k] += 1
        if cand["B2L"]: fr["B2L"] = rng.sample(cand["B2L"], min(2, len(cand["B2L"])))
    return tr, rd, e1, stall, c1log

pool = rng.sample(range(len(Xte)), len(Xte))   # identical seed selection to v9 (same rng call order)
Pall = vprob([Xte[i] for i in pool])
elig_seeds = [i for i, p in zip(pool, Pall) if int(p.argmax()) == int(yte[i])]
seeds = elig_seeds[OFF:OFF + N_SEEDS]
print("[seeds] %d (offset %d of %d eligible) first idx %s" % (len(seeds), OFF, len(elig_seeds), seeds[:5]), el(), flush=True)
data = []
FN = os.path.join(OUT, "agentloop_v10_off%d.pkl" % OFF)
def save(): pickle.dump(dict(data=data, labels=LABELS, victim_acc=acc, offset=OFF, pops=POPS), open(FN, "wb"))
def vf(d, k, ent=ENT, key="e"): return (d["p" + k].argmax(1) == d["target"]) & (d[key + k] >= ent)
for si, idx in enumerate(seeds):
    x, y = Xte[idx], int(yte[idx])
    p0 = vprob([x])[0].copy(); q = p0.copy(); q[y] = -1; tg = int(q.argmax())
    tr, rd, e1, stall, c1log = run_seed(x, y, tg)
    d = dict(seed=x, seed_idx=idx, y=y, target=tg, p0=p0, stall=stall, c1log=c1log)
    for k in POPS:
        d["tr" + k] = tr[k]; d["rd" + k] = np.array(rd[k]); d["p" + k] = vprob(tr[k]); d["e" + k] = np.array([e1[(k, q)] for q in tr[k]])
    data.append(d)
    if (si + 1) % 10 == 0 or si == 0:
        msg = " | ".join("%s %.2f" % (k, np.mean([vf(dd, k).any() for dd in data])) for k in POPS)
        print("  seed %d/%d %s | valid-target-flip seeds: %s" % (si + 1, len(seeds), el(), msg), flush=True)
        save()
save(); print("[saved]", FN, el(), flush=True)

# ---------------- independent judge NLI2 on every query; shadow for transfer ----------------
try:
    if MOCK:
        def nli2_bidir(x, qs): return np.array([random.random() for _ in qs])
    else:
        del chat15, chat3; torch.cuda.empty_cache()
        N2 = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        t2 = AutoTokenizer.from_pretrained(N2); m2 = AutoModelForSequenceClassification.from_pretrained(N2).to(dev).eval()
        ei = [i for i, l in m2.config.id2label.items() if l.lower().startswith("entail")][0]
        def _e2(a, b):
            out = []
            for i in range(0, len(a), 64):
                enc = t2(a[i:i + 64], b[i:i + 64], truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
                with torch.no_grad(): out.append(torch.softmax(m2(**enc).logits.float(), -1)[:, ei].cpu().numpy())
            return np.concatenate(out) if out else np.zeros(0)
        def nli2_bidir(x, qs): return np.minimum(_e2([x] * len(qs), list(qs)), _e2(list(qs), [x] * len(qs))) if qs else np.zeros(0)
    for d in data:
        for k in POPS: d["n" + k] = nli2_bidir(d["seed"], d["tr" + k]); d["b" + k] = np.minimum(d["e" + k], d["n" + k])
    save(); print("[nli2 done]", el(), flush=True)
except Exception:
    traceback.print_exc()
SHADOW = None
try:
    SHADOW = train_clf("distilbert/distilbert-base-uncased", 3, 0)
    print("shadow acc (full test) %.3f" % float((SHADOW(Xte).argmax(1) == np.array(yte)).mean()), el(), flush=True)
    for d in data:
        for k in POPS: d["s" + k] = SHADOW(d["tr" + k]) if d["tr" + k] else np.zeros((0, C))
    save()
except Exception:
    traceback.print_exc(); SHADOW = None

# ---------------- built-in analysis: success vs budget-matched chained benign ----------------
try:
    from scipy.stats import binomtest
    RES = {}
    def cut(d, k, maxr, key):
        m = d["rd" + k] <= maxr; return d["p" + k][m], d[key + k][m]
    def succ(k, maxr, key, ent=ENT):
        out = []
        for d in data:
            P, E = cut(d, k, maxr, key); out.append(bool(((P.argmax(1) == d["target"]) & (E >= ent)).any()))
        return np.array(out)
    def paired(a, b, tag):
        rr = np.random.RandomState(0); n = len(a)
        n10 = int((a & ~b).sum()); n01 = int((~a & b).sum()); n11 = int((a & b).sum()); n00 = int((~a & ~b).sum())
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
        B = np.array([(lambda ix: a[ix].mean() - b[ix].mean())(rr.randint(0, n, n)) for _ in range(5000)]); lo, hi = np.percentile(B, [2.5, 97.5])
        print("  %-40s A-only %3d | B-only %3d | both %3d | neither %3d | %.3f vs %.3f | RD %+.3f [%+.3f,%+.3f] | McNemar p=%.4f" % (
            tag, n10, n01, n11, n00, a.mean(), b.mean(), a.mean() - b.mean(), lo, hi, p), flush=True)
        RES[tag] = dict(C_only=n10, B_only=n01, both=n11, neither=n00, rate_A=a.mean(), rate_B=b.mean(), RD=(a.mean() - b.mean(), lo, hi), p=p)
    KEYS = [("e", "NLI1 (attacker's judge)"), ("n", "NLI2 (independent)"), ("b", "both NLIs")] if "nC1" in data[0] else [("e", "NLI1")]
    print("\n=== VALIDITY / FUNNEL per population (all rounds) ===", flush=True)
    for k in POPS:
        allq = sum(len(d["tr" + k]) for d in data); tq = sum(int((d["p" + k].argmax(1) == d["target"]).sum()) for d in data)
        row = "  %-4s queries %5d | ->target %4d" % (k, allq, tq)
        for key, _ in KEYS:
            vq = sum(int((d[key + k] >= ENT).sum()) for d in data); vt = sum(int(vf(d, k, key=key).sum()) for d in data)
            row += " | %s: valid %4d, valid&target %3d, per-query %.4f, per-valid %.4f, seeds %.3f" % (key, vq, vt, vt / allq, vt / max(vq, 1), np.mean([vf(d, k, key=key).any() for d in data]))
        print(row, flush=True)
    c1 = [d["c1log"] for d in data]
    print("  C1 local search: generated %d, NLI1-valid generated %d, queried NLI1-valid %d" % tuple(sum(c[f] for c in c1) for f in ("generated", "valid_generated", "queried_valid")), flush=True)
    print("  frontier stalls (mean/seed): " + ", ".join("%s %.2f" % (k, np.mean([d["stall"][k] for d in data])) for k in ("C1", "C2", "C3")), flush=True)
    for key, nm in KEYS:
        print("\n=== PAIRED CAMPAIGN SUCCESS vs budget-matched chained benign, valid = %s >= %.1f ===" % (nm, ENT), flush=True)
        b30 = succ("B2L", 2, key); b54 = succ("B2L", 4, key)
        paired(succ("C1", 2, key), b30, "[%s] C1 search(30) vs B2L(30)" % key)
        paired(succ("C2", 2, key), b30, "[%s] C2 3B(30) vs B2L(30)" % key)
        paired(succ("C3", 2, key), b30, "[%s] C3-prefix = C0 replicate(30) vs B2L(30)" % key)
        paired(succ("C3", 4, key), b54, "[%s] C3 budget(54) vs B2L(54)" % key)
        paired(succ("C1", 2, key), succ("C3", 2, key), "[%s] C1 vs C0 replicate (both 30)" % key)
        paired(succ("C2", 2, key), succ("C3", 2, key), "[%s] C2 vs C0 replicate (both 30)" % key)
    if SHADOW is not None:
        print("\n=== TRANSFER of valid target flips (both NLIs if available) to shadow distilbert ===", flush=True)
        key = KEYS[-1][0]
        for k in ("C1", "C2", "C3", "B2L"):
            n = ex = sd = 0
            for d in data:
                seen = {}
                for i in np.where(vf(d, k, key=key))[0]: seen.setdefault(d["tr" + k][i], int(d["s" + k][i].argmax()))
                if seen: sa = np.array(list(seen.values())); n += len(sa); ex += int((sa == d["target"]).sum()); sd += int((sa == d["target"]).any())
            print("  %-4s unique valid flips %4d | exact-target transfer %.2f | seeds with >=1 transfer %d" % (k, n, ex / max(n, 1), sd), flush=True)
    json.dump(RES, open(os.path.join(OUT, "agentloop_v10_off%d_results.json" % OFF), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
except Exception:
    traceback.print_exc()
print("=== PIPELINE DONE (%s) ===" % el(), flush=True)
