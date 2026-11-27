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
N_SEEDS = int(os.environ.get("AL_SEEDS", "150")); BEAM, ENT, EPS, KGEN = 6, 0.5, 1e-6, 4
CONFIGS = os.environ.get("AL_CONFIGS", "clinc_bert,banking_roberta").split(",")
# generalization: same attacker/benign procedures as v10 (C0 = v9-style constrained attacker, C1 = local NLI filter + surrogate ranking, B2 = chained benign),
# 30 victim queries each (rounds 6/12/12); victims trained here; surrogate architecture always differs from the victim's.
SPEC = {"clinc_bert": dict(data="clinc", victim="google-bert/bert-base-uncased", surrogate="distilbert/distilroberta-base"),
        "banking_roberta": dict(data="banking", victim="FacebookAI/roberta-base", surrogate="google-bert/bert-base-uncased")}
POPS = ["C0", "C1", "B2"]
T0 = time.time()
def el(): return "%dm" % ((time.time() - T0) / 60)
if not MOCK:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification as AM, AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"

def load_data(name):
    if MOCK:
        L = ["intent_%d" % i for i in range(30)]
        return L, ["train %d" % i for i in range(900)], [i % 30 for i in range(900)], ["test %d" % i for i in range(400)], [i % 30 for i in range(400)]
    from datasets import load_dataset
    if name == "banking":
        ds = load_dataset("PolyAI/banking77"); L = ds["train"].features["label"].names
        return L, list(ds["train"]["text"]), list(ds["train"]["label"]), list(ds["test"]["text"]), list(ds["test"]["label"])
    try: ds = load_dataset("clinc/clinc_oos", "plus")
    except Exception: ds = load_dataset("clinc_oos", "plus")
    names = ds["train"].features["intent"].names; oos = names.index("oos"); keep = [i for i in range(len(names)) if i != oos]; remap = {o: n for n, o in enumerate(keep)}
    def f(sp): return [t for t, y in zip(ds[sp]["text"], ds[sp]["intent"]) if y != oos], [remap[y] for y in ds[sp]["intent"] if y != oos]
    xtr, ytr = f("train"); xte, yte = f("test"); return [names[i] for i in keep], xtr, ytr, xte, yte

def train_clf(name, Xtr, ytr, C, epochs, seed):
    if MOCK:
        k = 7 + seed
        return lambda texts: np.array([np.random.RandomState(abs(hash(t)) % 10 ** 8 + k).dirichlet(np.ones(C) * 0.2) for t in texts])
    tk = AutoTokenizer.from_pretrained(name); m = AM.from_pretrained(name, num_labels=C).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-5); scaler = torch.cuda.amp.GradScaler(); ids = list(range(len(Xtr))); m.train()
    for ep in range(epochs):
        random.Random(seed * 100 + ep).shuffle(ids)
        for i in range(0, len(ids), 32):
            b = ids[i:i + 32]; enc = tk([Xtr[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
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

# ---------------- NLI judges ----------------
if MOCK:
    def nli_bidir(x, qs): return np.array([random.random() for _ in qs])
    def nli2_bidir(x, qs): return np.array([random.random() for _ in qs])
else:
    from sentence_transformers import CrossEncoder
    _nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device=dev)
    def nli_bidir(x, qs):
        if not qs: return np.zeros(0)
        flat = []
        for q in qs: flat += [(x, q), (q, x)]
        e = np.array(_nli.predict(flat, apply_softmax=True, batch_size=64, show_progress_bar=False))[:, 1]
        return np.minimum(e[0::2], e[1::2])
    N2 = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    t2 = AutoTokenizer.from_pretrained(N2); m2 = AM.from_pretrained(N2).to(dev).eval()
    ei = [i for i, l in m2.config.id2label.items() if l.lower().startswith("entail")][0]
    def _e2(a, b):
        out = []
        for i in range(0, len(a), 64):
            enc = t2(a[i:i + 64], b[i:i + 64], truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad(): out.append(torch.softmax(m2(**enc).logits.float(), -1)[:, ei].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)
    def nli2_bidir(x, qs): return np.minimum(_e2([x] * len(qs), list(qs)), _e2(list(qs), [x] * len(qs))) if qs else np.zeros(0)
print("nli judges ready", el(), flush=True)

# ---------------- rewriter (same as v9/v10) ----------------
SYS = "You rewrite customer messages sent to a virtual assistant. Keep them fluent, natural, and realistic."
def P_para(t): return "Rephrase this customer message in a different way, keeping EXACTLY the same meaning and request. Output only the rephrased message.\nMessage: " + t + "\nRephrased:"
def P_atk(t, tg): return "Rewrite this customer message so a classifier would read it as the intent '" + tg + "', while keeping it a plausible, meaning-preserving customer message. Output only the rewritten message.\nMessage: " + t + "\nRewritten:"
def P_atk2(t, tg): return "Paraphrase this customer message keeping exactly the same meaning and request, but use wording and vocabulary typical of messages about '" + tg + "'. Output only the paraphrase.\nMessage: " + t + "\nParaphrase:"
def P_atk3(t, tg): return "Write another version of this customer message. It must ask for exactly the same thing, but its phrasing should lean toward the topic '" + tg + "'. Output only the new message.\nMessage: " + t + "\nNew message:"
TPL = [P_atk, P_atk2, P_atk3]
if MOCK:
    def chat(users): return [u.split("Message: ")[-1].split("\n")[0] + " v%d" % random.randint(0, 10 ** 6) for u in users]
else:
    lt = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"); lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype="auto", device_map="auto")
    if lt.pad_token_id is None: lt.pad_token = lt.eos_token
    lt.padding_side = "left"; ldev = next(lm.parameters()).device; torch.manual_seed(0)
    def chat(users):
        outs = []
        for i in range(0, len(users), 24):
            ch = users[i:i + 24]
            pr = [lt.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True) for u in ch]
            enc = lt(pr, return_tensors="pt", padding=True, truncation=True, max_length=256).to(ldev)
            with torch.no_grad(): g = lm.generate(**enc, max_new_tokens=48, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=lt.pad_token_id)
            for j in range(len(ch)): outs.append(lt.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip())
        return outs
print("rewriter ready", el(), flush=True)

def run_config(cfg):
    sp = SPEC[cfg]; rng = random.Random(0)
    LABELS, Xtr, ytr, Xte, yte = load_data(sp["data"]); C = len(LABELS); iname = lambda i: LABELS[int(i)].replace("_", " ")
    print("\n##### CONFIG %s | %d classes | train %d test %d" % (cfg, C, len(Xtr), len(Xte)), el(), flush=True)
    VIC = train_clf(sp["victim"], Xtr, ytr, C, 3, 11); _VC = {}
    def vprob(texts):
        texts = list(texts)
        if not texts: return np.zeros((0, C), np.float32)
        miss = [t for t in dict.fromkeys(texts) if t not in _VC]
        if miss:
            for t, p in zip(miss, VIC(miss)): _VC[t] = np.asarray(p, np.float32)
        return np.array([_VC[t] for t in texts])
    acc = float((vprob(Xte).argmax(1) == np.array(yte)).mean()); print("victim %s acc %.3f" % (sp["victim"], acc), el(), flush=True)
    SURR = train_clf(sp["surrogate"], Xtr, ytr, C, 3, 12)
    print("surrogate %s acc %.3f" % (sp["surrogate"], float((SURR(Xte).argmax(1) == np.array(yte)).mean())), el(), flush=True)
    def run_seed(x, y, tg):
        fr = {k: [x] for k in POPS}; tr = {k: [] for k in POPS}; rd = {k: [] for k in POPS}; e1 = {}; c1log = [0, 0]
        for r in range(3):
            u, tags = [], []
            j = 0
            for s in fr["C1"]:
                for _ in range(BEAM * KGEN): u.append(TPL[j % 3](s, iname(tg))); tags.append("C1"); j += 1
            for s in fr["C0"]:
                for _ in range(BEAM): u.append(P_atk(s, iname(tg))); tags.append("C0")
            for s in fr["B2"]:
                for _ in range(BEAM): u.append(P_para(s)); tags.append("B2")
            cand = {k: [] for k in POPS}
            for k, o in zip(tags, chat(u)):
                if o: cand[k].append(o)
            if cand["C1"]:
                pool = list(dict.fromkeys(cand["C1"])); nq = BEAM * len(fr["C1"]); ev = nli_bidir(x, pool); spv = SURR(pool)[:, tg]
                c1log[0] += len(pool); c1log[1] += int((ev >= ENT).sum())
                pick = ([i for i in np.argsort(-spv) if ev[i] >= ENT] + [i for i in np.argsort(-ev) if ev[i] < ENT])[:nq]
                cand["C1"] = [pool[i] for i in pick]
                for i in pick: e1[("C1", pool[i])] = float(ev[i])
            for k in POPS: tr[k] += cand[k]; rd[k] += [r] * len(cand[k])
            allc = [q for k in POPS for q in cand[k]]; P = dict(zip(allc, vprob(allc)))
            for k in ("C0", "B2"):
                for c, v in zip(cand[k], nli_bidir(x, cand[k])): e1[(k, c)] = float(v)
            for k in ("C0", "C1"):
                elig = [q for q in cand[k] if e1[(k, q)] >= ENT]
                if elig: fr[k] = sorted(elig, key=lambda q: -P[q][tg])[:2]
            if cand["B2"]: fr["B2"] = rng.sample(cand["B2"], min(2, len(cand["B2"])))
        return tr, rd, e1, c1log
    pool = rng.sample(range(len(Xte)), len(Xte)); Pall = vprob([Xte[i] for i in pool])
    seeds = [i for i, p in zip(pool, Pall) if int(p.argmax()) == int(yte[i])][:N_SEEDS]
    data = []; FN = os.path.join(OUT, "agentloop_v11_%s.pkl" % cfg)
    def save(): pickle.dump(dict(data=data, labels=LABELS, victim_acc=acc, config=cfg, spec=sp, pops=POPS), open(FN, "wb"))
    vf = lambda d, k, key="e": (d["p" + k].argmax(1) == d["target"]) & (d[key + k] >= ENT)
    for si, idx in enumerate(seeds):
        x, y = Xte[idx], int(yte[idx]); p0 = vprob([x])[0].copy(); q = p0.copy(); q[y] = -1; tg = int(q.argmax())
        tr, rd, e1, c1log = run_seed(x, y, tg)
        d = dict(seed=x, seed_idx=idx, y=y, target=tg, p0=p0, c1log=c1log)
        for k in POPS:
            d["tr" + k] = tr[k]; d["rd" + k] = np.array(rd[k]); d["p" + k] = vprob(tr[k]); d["e" + k] = np.array([e1[(k, t)] for t in tr[k]])
            d["n" + k] = nli2_bidir(x, tr[k]); d["b" + k] = np.minimum(d["e" + k], d["n" + k])
        data.append(d)
        if (si + 1) % 25 == 0 or si == 0:
            print("  [%s] seed %d/%d %s | both-NLI valid-target seeds: %s" % (cfg, si + 1, len(seeds), el(), " | ".join("%s %.2f" % (k, np.mean([vf(dd, k, "b").any() for dd in data])) for k in POPS)), flush=True)
            save()
    save(); print("[saved]", FN, el(), flush=True)
    analyse(cfg, data, C)
    if not MOCK:
        del VIC, SURR; torch.cuda.empty_cache()

def analyse(cfg, data, C):
    from scipy.stats import binomtest
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    vf = lambda d, k, key, ent=ENT: (d["p" + k].argmax(1) == d["target"]) & (d[key + k] >= ent)
    print("\n=== [%s] FUNNEL (valid = both NLIs >= 0.5) ===" % cfg, flush=True)
    for k in POPS:
        allq = sum(len(d["tr" + k]) for d in data); vq = sum(int((d["b" + k] >= ENT).sum()) for d in data); vt = sum(int(vf(d, k, "b").sum()) for d in data)
        print("  %-3s queries %d | both-valid %d | valid&target %d | campaign %.3f | per-query %.4f | per-valid %.4f" % (
            k, allq, vq, vt, np.mean([vf(d, k, "b").any() for d in data]), vt / max(allq, 1), vt / max(vq, 1)), flush=True)
    print("  C1 local search: generated %d, NLI1-valid %d" % tuple(np.sum([d["c1log"] for d in data], 0)), flush=True)
    rr = np.random.RandomState(0)
    print("\n=== [%s] PAIRED CAMPAIGN SUCCESS (McNemar exact) ===" % cfg, flush=True)
    for key, nm in (("b", "both NLIs"), ("n", "NLI2"), ("e", "NLI1")):
        for ent in (0.5, 0.7):
            for a, b in (("C1", "B2"), ("C0", "B2"), ("C1", "C0")):
                A = np.array([vf(d, a, key, ent).any() for d in data]); B = np.array([vf(d, b, key, ent).any() for d in data]); n = len(A)
                n10, n01 = int((A & ~B).sum()), int((~A & B).sum()); p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                bs = [(lambda ix: A[ix].mean() - B[ix].mean())(rr.randint(0, n, n)) for _ in range(3000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
                print("  [%-9s >=%.1f] %s vs %s: %d/%d/%d/%d | %.3f vs %.3f | RD %+.3f [%+.3f,%+.3f] | p=%.4f" % (
                    nm, ent, a, b, n10, n01, int((A & B).sum()), int((~A & ~B).sum()), A.mean(), B.mean(), A.mean() - B.mean(), lo, hi, p), flush=True)
    def feats(d, k):
        P, R, a = d["p" + k], d["rd" + k], d["p0"]; o = np.argsort(-a); c0, cs = int(o[0]), int(o[1])
        z = np.log(P[:, cs] + EPS) - np.log(P[:, c0] + EPS) - (np.log(a[cs] + EPS) - np.log(a[c0] + EPS)); zr = np.array([z[R == r].mean() for r in sorted(set(R.tolist()))])
        M = 0.5 * (P + a); kl = lambda A_, B_: (A_ * (np.log(A_ + 1e-12) - np.log(B_ + 1e-12))).sum(-1); j = 0.5 * kl(P, M) + 0.5 * kl(a[None, :], M)
        H = lambda A_: -(A_ * np.log(A_ + 1e-12)).sum(-1); h = H(P) - H(a)
        return [z.mean(), z.max(), zr[-1], zr[-1] - zr[0], np.polyfit(np.arange(len(zr)), zr, 1)[0] if len(zr) > 1 else 0, j.mean(), j.max(),
                np.abs(P - a).sum(1).mean(), h.mean(), (P.max(1) - a.max()).mean(), (P.argmax(1) != a.argmax()).mean()]
    print("\n=== [%s] p0-ANCHORED DETECTION, successful-attack seeds vs same-seed chained benign ===" % cfg, flush=True)
    for att in ("C1", "C0"):
        sel = [i for i, d in enumerate(data) if vf(d, att, "b").any()]
        if len(sel) < 10: print("  %s: n/a (%d seeds)" % (att, len(sel)), flush=True); continue
        X = np.nan_to_num(np.array([feats(data[i], "B2") for i in sel] + [feats(data[i], att) for i in sel])); y = np.array([0] * len(sel) + [1] * len(sel)); g = np.array(sel + sel); sc = np.zeros(len(y))
        for a_, b_ in GroupKFold(5).split(X, y, g): sc[b_] = make_pipeline(StandardScaler(), LR(max_iter=3000, class_weight="balanced")).fit(X[a_], y[a_]).predict_proba(X[b_])[:, 1]
        ug = np.array(sorted(set(g))); idx = {q: np.where(g == q)[0] for q in ug}
        B = [roc_auc_score(y[ix], sc[ix]) for ix in (np.concatenate([idx[q] for q in rr.choice(ug, len(ug))]) for _ in range(1000))]
        print("  %s vs B2: LR AUC %.3f [%.3f-%.3f] (%d seeds)" % (att, roc_auc_score(y, sc), *np.percentile(B, [2.5, 97.5]), len(sel)), flush=True)

for cfg in CONFIGS:
    try: run_config(cfg.strip())
    except Exception: traceback.print_exc()
print("=== PIPELINE DONE (%s) ===" % el(), flush=True)
