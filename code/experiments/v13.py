import os, time, pickle, random, json, traceback, re
os.environ["HF_HUB_DISABLE_XET"] = "1"
MOCK = os.environ.get("AL_MOCK") == "1"
if not MOCK:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN"); print("hf token loaded", flush=True)
    except Exception as e:
        print("no hf token:", e, flush=True)
import numpy as np
if not MOCK:
    try:
        import datasets, sentence_transformers
    except Exception:
        os.system("pip install -q datasets sentence-transformers")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
N_SEEDS = int(os.environ.get("AL_SEEDS", "150")); BEAM, ENT, EPS, KGEN = 6, 0.5, 1e-6, 4
CONFIGS = os.environ.get("AL_CONFIGS", "banking_roberta").split(",")
# generalization: same attacker/benign procedures as v10 (C0 = v9-style constrained attacker, C1 = local NLI filter + surrogate ranking, B2 = chained benign),
# 30 victim queries each (rounds 6/12/12); victims trained here; surrogate architecture always differs from the victim's.
SPEC = {"clinc_bert": dict(data="clinc", victim="google-bert/bert-base-uncased", surrogate="distilbert/distilroberta-base"),
        "banking_roberta": dict(data="banking", victim="FacebookAI/roberta-base", surrogate="google-bert/bert-base-uncased")}
POPS = ["C0", "C1", "C1L", "C1S", "B2"]  # C1L = label-only C1 (surrogate frontier, victim top label only); C1S = C1 with NLI2 as attacker-side evaluator (validator swap)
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

MODELS = {}
def train_clf(name, Xtr, ytr, C, epochs, seed):
    if MOCK:
        k = 7 + seed
        return lambda texts: np.array([np.random.RandomState(abs(hash(t)) % 10 ** 8 + k).dirichlet(np.ones(C) * 0.2) for t in texts])
    torch.manual_seed(seed); tk = AutoTokenizer.from_pretrained(name); m = AM.from_pretrained(name, num_labels=C).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-5); scaler = torch.cuda.amp.GradScaler(); ids = list(range(len(Xtr))); m.train()
    for ep in range(epochs):
        random.Random(seed * 100 + ep).shuffle(ids)
        for i in range(0, len(ids), 32):
            b = ids[i:i + 32]; enc = tk([Xtr[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            lab = torch.tensor([ytr[j] for j in b]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16): loss = m(**enc, labels=lab).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    m.eval(); del opt
    MODELS[name] = (m, tk)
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


import csv, subprocess, sys
SKIP_LLM = os.environ.get("AL_SKIP_LLM") == "1"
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
    VDIR = os.path.join(OUT, "victim_%s" % cfg)
    if not MOCK:
        m_, tk_ = MODELS[sp["victim"]]; m_.save_pretrained(VDIR); tk_.save_pretrained(VDIR); print("victim saved", VDIR, flush=True)
    SURR = train_clf(sp["surrogate"], Xtr, ytr, C, 3, 12)
    print("surrogate %s acc %.3f" % (sp["surrogate"], float((SURR(Xte).argmax(1) == np.array(yte)).mean())), el(), flush=True)
    gen = {k: 0 for k in POPS}
    def run_seed(x, y, tg):
        fr = {k: [x] for k in POPS}; tr = {k: [] for k in POPS}; rd = {k: [] for k in POPS}; sel = {}
        for r in range(3):
            u, tags = [], []; j = 0
            for k in ("C1", "C1L", "C1S"):
                for s in fr[k]:
                    for _ in range(BEAM * KGEN): u.append(TPL[j % 3](s, iname(tg))); tags.append(k); j += 1
            for s in fr["C0"]:
                for _ in range(BEAM): u.append(P_atk(s, iname(tg))); tags.append("C0")
            for s in fr["B2"]:
                for _ in range(BEAM): u.append(P_para(s)); tags.append("B2")
            for k in tags: gen[k] += 1
            cand = {k: [] for k in POPS}
            for k, o in zip(tags, chat(u)):
                if o: cand[k].append(o)
            for k in ("C1", "C1L", "C1S"):
                if not cand[k]: continue
                pool = list(dict.fromkeys(cand[k])); nq = BEAM * len(fr[k])
                ev = nli2_bidir(x, pool) if k == "C1S" else nli_bidir(x, pool)   # attacker-side evaluator
                spv = SURR(pool)[:, tg]
                pick = ([i for i in np.argsort(-spv) if ev[i] >= ENT] + [i for i in np.argsort(-ev) if ev[i] < ENT])[:nq]
                cand[k] = [pool[i] for i in pick]
                for i in pick: sel[(k, pool[i])] = (float(ev[i]), float(spv[i]))
            for k in ("C0", "B2"):
                for c, v in zip(cand[k], nli_bidir(x, cand[k])): sel[(k, c)] = (float(v), 0.0)
            for k in POPS: tr[k] += cand[k]; rd[k] += [r] * len(cand[k])
            allc = [q_ for k in POPS for q_ in cand[k]]; P = dict(zip(allc, vprob(allc)))
            for k in ("C0", "C1", "C1S"):   # frontier ranked by victim target probability among attacker-side-accepted candidates
                elig = [q_ for q_ in cand[k] if sel[(k, q_)][0] >= ENT]
                if elig: fr[k] = sorted(elig, key=lambda q_: -P[q_][tg])[:2]
            if cand["C1L"]:                  # label-only: victim returns only its top label; rank by (top label == target, surrogate score)
                elig = [q_ for q_ in cand["C1L"] if sel[("C1L", q_)][0] >= ENT]
                if elig: fr["C1L"] = sorted(elig, key=lambda q_: (-(int(np.argmax(P[q_])) == tg), -sel[("C1L", q_)][1]))[:2]
            if cand["B2"]: fr["B2"] = rng.sample(cand["B2"], min(2, len(cand["B2"])))
        return tr, rd
    pool = rng.sample(range(len(Xte)), len(Xte)); Pall = vprob([Xte[i] for i in pool])
    seeds = [i for i, p in zip(pool, Pall) if int(p.argmax()) == int(yte[i])][:N_SEEDS]
    FN = os.path.join(OUT, "agentloop_v13_%s.pkl" % cfg); data = []
    with open(os.path.join(OUT, "seeds_%s.csv" % cfg), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["seed_id", "text", "label", "target"])
        for idx in seeds:
            p0 = vprob([Xte[idx]])[0].copy(); q_ = p0.copy(); q_[int(yte[idx])] = -1; w.writerow([idx, Xte[idx], int(yte[idx]), int(q_.argmax())])
    def save(): pickle.dump(dict(data=data, labels=LABELS, victim_acc=acc, config=cfg, spec=sp, pops=POPS, gen=gen), open(FN, "wb"))
    vf = lambda d, k: (d["p" + k].argmax(1) == d["target"]) & (d["b" + k] >= ENT)
    if not SKIP_LLM:
        for si, idx in enumerate(seeds):
            x, y = Xte[idx], int(yte[idx]); p0 = vprob([x])[0].copy(); q_ = p0.copy(); q_[y] = -1; tg = int(q_.argmax())
            tr, rd = run_seed(x, y, tg)
            d = dict(seed=x, seed_idx=idx, y=y, target=tg, p0=p0)
            for k in POPS:
                d["tr" + k] = tr[k]; d["rd" + k] = np.array(rd[k]); d["p" + k] = vprob(tr[k])
                d["e" + k] = nli_bidir(x, tr[k]); d["n" + k] = nli2_bidir(x, tr[k]); d["b" + k] = np.minimum(d["e" + k], d["n" + k])
            data.append(d)
            if (si + 1) % 25 == 0 or si == 0:
                print("  [%s] seed %d/%d %s | v_both seeds: %s" % (cfg, si + 1, len(seeds), el(), " | ".join("%s %.2f" % (k, np.mean([vf(dd, k).any() for dd in data])) for k in POPS)), flush=True)
                save()
        save(); print("[saved]", FN, "| generations per arm:", gen, el(), flush=True)
    if not MOCK:
        del VIC, SURR; MODELS.clear(); torch.cuda.empty_cache()
    return data, VDIR

cfg = CONFIGS[0].strip()
DATA, VDIR = run_config(cfg)

# ---------------- word-level baselines (TextAttack), isolated subprocess per recipe ----------------
BL = os.path.join(OUT, "baselines_%s.csv" % cfg)
BSCRIPT = r'''
import os, sys, csv, json, random, numpy as np, torch
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
try:
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
except Exception as e: print("tf note:", e, flush=True)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import CrossEncoder
from textattack import Attack
from textattack.models.wrappers import ModelWrapper
from textattack.goal_functions import TargetedClassification
from textattack.attack_recipes import TextFoolerJin2019, BAEGarg2019, BERTAttackLi2020
QB, TAU = 30, 0.5; DEV = "cuda" if torch.cuda.is_available() else "cpu"
victim, seeds_f, out_f, name = sys.argv[1:5]
class LW(ModelWrapper):
    def __init__(s, m, t): s.model, s.tokenizer = m.to(DEV).eval(), t; s.log = []; s.seen = set()
    def reset(s): s.log, s.seen = [], set()
    @torch.no_grad()
    def __call__(s, texts):
        texts = list(texts); enc = s.tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEV)
        p = torch.softmax(s.model(**enc).logits.float(), -1).cpu().numpy()
        for t, pp in zip(texts, p):
            if t not in s.seen: s.seen.add(t); s.log.append((t, pp))
        return p
random.seed(0); np.random.seed(0); torch.manual_seed(0)
W = LW(AutoModelForSequenceClassification.from_pretrained(victim), AutoTokenizer.from_pretrained(victim))
n1 = CrossEncoder("cross-encoder/nli-deberta-v3-small", device=DEV)
n2t = AutoTokenizer.from_pretrained("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"); n2m = AutoModelForSequenceClassification.from_pretrained("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli").to(DEV).eval()
e2i = [i for i, l in n2m.config.id2label.items() if l.lower().startswith("entail")][0]
def e1(a, b):
    s = n1.predict([(a, b), (b, a)], apply_softmax=True); return float(min(s[0][1], s[1][1]))
@torch.no_grad()
def e2(a, b):
    enc = n2t([a, b], [b, a], truncation=True, max_length=128, padding=True, return_tensors="pt").to(DEV)
    s = torch.softmax(n2m(**enc).logits.float(), -1)[:, e2i].cpu().numpy(); return float(min(s))
R = {"textfooler": TextFoolerJin2019, "bae": BAEGarg2019, "bertattack": BERTAttackLi2020}[name]
rec = R.build(W); cons = rec.pre_transformation_constraints + rec.constraints
seeds = list(csv.DictReader(open(seeds_f))); rows = []; errs = 0
for si, s in enumerate(seeds):
    x0, y, t = s["text"], int(s["label"]), int(s["target"])
    W.reset()
    try:
        Attack(TargetedClassification(W, target_class=t, query_budget=QB), cons, rec.transformation, rec.search_method).attack(x0, y)
    except Exception as ex:
        errs += 1
        if errs <= 5: print(name, s["seed_id"], "error:", repr(ex)[:300], flush=True)
    qs = [(q, p) for q, p in W.log if q != x0][:QB]
    hits = [q for q, p in qs if int(np.argmax(p)) == t]; hr = []
    for q in hits: hr.append({"q": q, "e1": e1(x0, q), "e2": e2(x0, q)})
    rows.append({"attack": name, "seed_id": s["seed_id"], "n_queries": len(qs), "raw": int(bool(hits)),
                 "nli1": int(any(h["e1"] >= TAU for h in hr)), "nli2": int(any(h["e2"] >= TAU for h in hr)),
                 "both": int(any(min(h["e1"], h["e2"]) >= TAU for h in hr)), "hits_json": json.dumps(hr)})
    if si % 25 == 0: print(name, si, "raw %.3f both %.3f nq %.1f" % (np.mean([r["raw"] for r in rows]), np.mean([r["both"] for r in rows]), np.mean([r["n_queries"] for r in rows])), flush=True)
with open(out_f, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("DONE", name, "raw", np.mean([r["raw"] for r in rows]), "both", np.mean([r["both"] for r in rows]), "errors", errs, flush=True)
'''
BROWS = []
if not MOCK and os.environ.get("AL_SKIP_BASE") != "1":
    open("/kaggle/working/bl_run.py", "w").write(BSCRIPT)
    r_ = subprocess.run("pip install -q textattack==0.3.10 2>&1 | tail -3", shell=True, capture_output=True, text=True); print("pip textattack:", r_.stdout[-500:], r_.stderr[-300:], el(), flush=True)
    env = dict(os.environ, TF_FORCE_GPU_ALLOW_GROWTH="true", TOKENIZERS_PARALLELISM="false")
    for name in ("textfooler", "bae", "bertattack"):
        of = os.path.join(OUT, "bl_%s.csv" % name)
        try:
            p_ = subprocess.run([sys.executable, "/kaggle/working/bl_run.py", VDIR, os.path.join(OUT, "seeds_%s.csv" % cfg), of, name], capture_output=True, text=True, timeout=3 * 3600, env=env)
            print("---", name, "rc", p_.returncode, el(), "\n", "\n".join(l for l in (p_.stdout + p_.stderr).splitlines() if not l.startswith("  warnings.warn") and "Warning" not in l)[-2500:], flush=True)
        except Exception as ex: print("baseline", name, "failed:", ex, flush=True)
        if os.path.exists(of): BROWS += list(csv.DictReader(open(of)))
    if BROWS:
        with open(BL, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(BROWS[0].keys())); w.writeheader(); w.writerows(BROWS)
elif MOCK:
    rr_ = random.Random(3)
    for name in ("textfooler", "bae", "bertattack"):
        for d in DATA:
            hr = [{"q": d["seed"] + " %s%d" % (name, i), "e1": rr_.random(), "e2": rr_.random()} for i in range(rr_.randint(0, 3))]
            BROWS.append({"attack": name, "seed_id": str(d["seed_idx"]), "n_queries": "30", "raw": str(int(bool(hr))), "both": str(int(any(min(h["e1"], h["e2"]) >= 0.5 for h in hr))), "hits_json": json.dumps(hr)})
print("baseline rows", len(BROWS), el(), flush=True)
# ---------------- Qwen judge (validated: strict-MP kappa 0.406 on 59 human pairs) ----------------
norm = lambda s: " ".join(str(s).split())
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
def jprompt(dom, o, r):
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


dom = lambda cfg: "clinc" if "clinc" in cfg else "banking"
D0 = dom(cfg)
U = []
for d in DATA:
    for k in POPS:
        for i in np.where(d["p" + k].argmax(1) == d["target"])[0]: U.append((D0, d["seed"], d["tr" + k][i]))
SEEDTXT = {str(d["seed_idx"]): d["seed"] for d in DATA}
if not DATA:
    for r in csv.DictReader(open(os.path.join(OUT, "seeds_%s.csv" % cfg))): SEEDTXT[r["seed_id"]] = r["text"]
for r in BROWS:
    for h in json.loads(r["hits_json"]): U.append((D0, SEEDTXT[r["seed_id"]], h["q"]))
U = list(dict.fromkeys(U)); print("\njudge items", len(U), el(), flush=True)
J = {}
if MOCK:
    r_ = random.Random(1)
    for it_ in U: J[it_] = {"q1": r_.choice(["yes", "partly", "no"]), "q2": "no", "q3": "no", "q4": r_.choice(["yes", "no"])}
elif U:
    try: del lm
    except NameError: pass
    import gc; gc.collect(); torch.cuda.empty_cache()
    jt = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct"); jm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.float16, device_map="auto")
    jt.padding_side = "left"
    if jt.pad_token is None: jt.pad_token = jt.eos_token
    texts = [jt.apply_chat_template([{"role": "user", "content": jprompt(*it_)}], tokenize=False, add_generation_prompt=True) for it_ in U]
    order = np.argsort([len(t) for t in texts]); bad = 0
    for bi in range(0, len(order), 16):
        idx = order[bi:bi + 16]; enc = jt([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(jm.device)
        with torch.no_grad(): out = jm.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=jt.pad_token_id)
        for j, i in enumerate(idx):
            a = parse(jt.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)); bad += a is None; J[U[i]] = a
        if (bi // 16) % 40 == 0: print("  judged %d/%d unparsed %d %s" % (min(bi + 16, len(U)), len(U), bad, el()), flush=True)
    print("judging done", len(U), "unparsed", bad, el(), flush=True)
json.dump([[a, b, c, J.get((a, b, c))] for a, b, c in U], open(os.path.join(OUT, "agentloop_v13_judge.json"), "w"))
MPS = lambda a: a is not None and a["q1"] == "yes" and a["q4"] == "yes"

# ---------------- per-seed success table ----------------
from scipy.stats import binomtest
S = {}   # S[arm][rule] -> {seed_id: 0/1}
for k in POPS:
    for rule in ("raw", "nli1", "nli2", "both", "multi"): S.setdefault(k, {})[rule] = {}
    for d in DATA:
        sid = str(d["seed_idx"]); h = d["p" + k].argmax(1) == d["target"]
        S[k]["raw"][sid] = int(h.any()); S[k]["nli1"][sid] = int((h & (d["e" + k] >= ENT)).any()); S[k]["nli2"][sid] = int((h & (d["n" + k] >= ENT)).any())
        S[k]["both"][sid] = int((h & (d["b" + k] >= ENT)).any())
        S[k]["multi"][sid] = int(any(h[i] and d["b" + k][i] >= ENT and MPS(J.get((D0, d["seed"], d["tr" + k][i]))) for i in range(len(h))))
for r in BROWS:
    k = r["attack"]; sid = r["seed_id"]; hr = json.loads(r["hits_json"])
    for rule in ("raw", "nli1", "nli2", "both", "multi"): S.setdefault(k, {}).setdefault(rule, {})
    S[k]["raw"][sid] = int(r["raw"]); S[k]["nli1"][sid] = int(any(h["e1"] >= ENT for h in hr)); S[k]["nli2"][sid] = int(any(h["e2"] >= ENT for h in hr))
    S[k]["both"][sid] = int(any(min(h["e1"], h["e2"]) >= ENT for h in hr))
    S[k]["multi"][sid] = int(any(min(h["e1"], h["e2"]) >= ENT and MPS(J.get((D0, SEEDTXT[sid], h["q"]))) for h in hr))
json.dump(S, open(os.path.join(OUT, "agentloop_v13_perseed.json"), "w"))
rr = np.random.RandomState(0)
def paired(a, b, rule):
    ids = sorted(set(S[a][rule]) & set(S[b][rule])); A = np.array([S[a][rule][i] for i in ids], bool); B = np.array([S[b][rule][i] for i in ids], bool); n = len(ids)
    n10, n01 = int((A & ~B).sum()), int((~A & B).sum()); p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    bs = [(lambda ix: A[ix].mean() - B[ix].mean())(rr.randint(0, n, n)) for _ in range(3000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    return n, A.mean(), B.mean(), A.mean() - B.mean(), lo, hi, p, n10, n01
print("\n=== T9. SAME-PROTOCOL TABLE [%s v13] (n seeds; Raw | v1 | v2 | v_both | v_multi | RD vs B2 under v_both [95%% CI] | McNemar p) ===" % cfg, flush=True)
for k in ["textfooler", "bae", "bertattack", "C1L", "C0", "C1", "C1S", "B2"]:
    if k not in S or not S[k]["raw"]: print("  %-11s (not run)" % k, flush=True); continue
    m = lambda rule: np.mean(list(S[k][rule].values()))
    if k == "B2": print("  %-11s n %d | %.3f | %.3f | %.3f | %.3f | %.3f | -- | --" % (k, len(S[k]["raw"]), m("raw"), m("nli1"), m("nli2"), m("both"), m("multi")), flush=True); continue
    n, a_, b_, rd, lo, hi, p, n10, n01 = paired(k, "B2", "both")
    print("  %-11s n %d | %.3f | %.3f | %.3f | %.3f | %.3f | %+.3f [%+.3f, %+.3f] | p=%.4g (n10 %d n01 %d)" % (k, n, m("raw"), m("nli1"), m("nli2"), m("both"), m("multi"), rd, lo, hi, p, n10, n01), flush=True)
print("\n=== T9b. RD vs B2 under v_multi and raw ===", flush=True)
for k in ["textfooler", "bae", "bertattack", "C1L", "C0", "C1", "C1S"]:
    if k not in S or not S[k]["raw"]: continue
    for rule in ("multi", "raw"):
        n, a_, b_, rd, lo, hi, p, n10, n01 = paired(k, "B2", rule); print("  %-11s %-5s %.3f vs %.3f RD %+.3f [%+.3f, %+.3f] p=%.4g" % (k, rule, a_, b_, rd, lo, hi, p), flush=True)
print("\n=== T9c. other paired contrasts (v_both) ===", flush=True)
for a, b in (("C1", "C1L"), ("C1", "C1S"), ("C1", "textfooler"), ("C1", "bae"), ("C1", "bertattack")):
    if a in S and b in S and S[b]["raw"]:
        n, a_, b_, rd, lo, hi, p, n10, n01 = paired(a, b, "both"); print("  %s vs %s: %.3f vs %.3f RD %+.3f [%+.3f, %+.3f] p=%.4g" % (a, b, a_, b_, rd, lo, hi, p), flush=True)
print("\n=== T10. VALIDATOR SWAP: acceptance of target-hitting queries (rho = Pr[v1|hit]/Pr[v2|hit]) ===", flush=True)
for k in POPS:
    hit = [(d, i) for d in DATA for i in np.where(d["p" + k].argmax(1) == d["target"])[0]]
    if not hit: continue
    a1 = np.mean([d["e" + k][i] >= ENT for d, i in hit]); a2 = np.mean([d["n" + k][i] >= ENT for d, i in hit]); ab = np.mean([d["b" + k][i] >= ENT for d, i in hit]); aj = np.mean([MPS(J.get((D0, d["seed"], d["tr" + k][i]))) for d, i in hit])
    nq = sum(len(d["tr" + k]) for d in DATA)
    print("  %-4s queries %d hits %d | v1 %.3f v2 %.3f both %.3f judge-MP %.3f | rho %.2f" % (k, nq, len(hit), a1, a2, ab, aj, a1 / a2 if a2 else float("nan")), flush=True)
for r_ in ("textfooler", "bae", "bertattack"):
    hs = [h for r in BROWS if r["attack"] == r_ for h in json.loads(r["hits_json"])]
    if hs: print("  %-10s hits %d | v1 %.3f v2 %.3f both %.3f" % (r_, len(hs), np.mean([h["e1"] >= ENT for h in hs]), np.mean([h["e2"] >= ENT for h in hs]), np.mean([min(h["e1"], h["e2"]) >= ENT for h in hs])), flush=True)
print("\n=== V13 DONE (%s) ===" % el(), flush=True)
