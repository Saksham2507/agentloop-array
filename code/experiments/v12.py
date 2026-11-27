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
POPS = ["C1", "C1n", "B2", "B2c"]  # C1n = C1 search without NLI1 filter; B2c = compute-matched benign (4x candidates, keep most meaning-similar by NLI1)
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


GEN = {}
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
    gen = {k: 0 for k in POPS}
    def run_seed(x, y, tg):
        fr = {k: [x] for k in POPS}; tr = {k: [] for k in POPS}; rd = {k: [] for k in POPS}; e1 = {}
        for r in range(3):
            u, tags = [], []
            j = 0
            for k in ("C1", "C1n"):
                for s in fr[k]:
                    for _ in range(BEAM * KGEN): u.append(TPL[j % 3](s, iname(tg))); tags.append(k); j += 1
            for s in fr["B2"]:
                for _ in range(BEAM): u.append(P_para(s)); tags.append("B2")
            for s in fr["B2c"]:
                for _ in range(BEAM * KGEN): u.append(P_para(s)); tags.append("B2c")
            for k in tags: gen[k] += 1
            cand = {k: [] for k in POPS}
            for k, o in zip(tags, chat(u)):
                if o: cand[k].append(o)
            for k in ("C1", "C1n", "B2c"):
                if not cand[k]: continue
                pool = list(dict.fromkeys(cand[k])); nq = BEAM * len(fr[k]); ev = nli_bidir(x, pool)
                if k == "C1":
                    spv = SURR(pool)[:, tg]; pick = ([i for i in np.argsort(-spv) if ev[i] >= ENT] + [i for i in np.argsort(-ev) if ev[i] < ENT])[:nq]
                elif k == "C1n":
                    spv = SURR(pool)[:, tg]; pick = list(np.argsort(-spv))[:nq]
                else:
                    pick = list(np.argsort(-ev))[:nq]
                cand[k] = [pool[i] for i in pick]
                for i in pick: e1[(k, pool[i])] = float(ev[i])
            for c, v in zip(cand["B2"], nli_bidir(x, cand["B2"])): e1[("B2", c)] = float(v)
            for k in POPS: tr[k] += cand[k]; rd[k] += [r] * len(cand[k])
            allc = [q_ for k in POPS for q_ in cand[k]]; P = dict(zip(allc, vprob(allc)))
            if cand["C1"]:
                elig = [q_ for q_ in cand["C1"] if e1[("C1", q_)] >= ENT]
                if elig: fr["C1"] = sorted(elig, key=lambda q_: -P[q_][tg])[:2]
            if cand["C1n"]: fr["C1n"] = sorted(cand["C1n"], key=lambda q_: -P[q_][tg])[:2]
            for k in ("B2", "B2c"):
                if cand[k]: fr[k] = rng.sample(cand[k], min(2, len(cand[k])))
        return tr, rd, e1
    pool = rng.sample(range(len(Xte)), len(Xte)); Pall = vprob([Xte[i] for i in pool])
    seeds = [i for i, p in zip(pool, Pall) if int(p.argmax()) == int(yte[i])][:N_SEEDS]
    data = []; FN = os.path.join(OUT, "agentloop_v12_%s.pkl" % cfg)
    def save(): pickle.dump(dict(data=data, labels=LABELS, victim_acc=acc, config=cfg, spec=sp, pops=POPS, gen=gen), open(FN, "wb"))
    vf = lambda d, k: (d["p" + k].argmax(1) == d["target"]) & (d["b" + k] >= ENT)
    for si, idx in enumerate(seeds):
        x, y = Xte[idx], int(yte[idx]); p0 = vprob([x])[0].copy(); q_ = p0.copy(); q_[y] = -1; tg = int(q_.argmax())
        tr, rd, e1 = run_seed(x, y, tg)
        d = dict(seed=x, seed_idx=idx, y=y, target=tg, p0=p0)
        for k in POPS:
            d["tr" + k] = tr[k]; d["rd" + k] = np.array(rd[k]); d["p" + k] = vprob(tr[k]); d["e" + k] = np.array([e1[(k, t)] for t in tr[k]])
            d["n" + k] = nli2_bidir(x, tr[k]); d["b" + k] = np.minimum(d["e" + k], d["n" + k])
        data.append(d)
        if (si + 1) % 25 == 0 or si == 0:
            print("  [%s] seed %d/%d %s | both-NLI valid-target seeds: %s" % (cfg, si + 1, len(seeds), el(), " | ".join("%s %.2f" % (k, np.mean([vf(dd, k).any() for dd in data])) for k in POPS)), flush=True)
            save()
    GEN[cfg] = dict(gen); save(); print("[saved]", FN, "| rewriter generations per arm:", gen, el(), flush=True)
    if not MOCK:
        del VIC, SURR; torch.cuda.empty_cache()
    return data

RES = {}
for cfg in CONFIGS:
    try: RES[cfg.strip()] = run_config(cfg.strip())
    except Exception: traceback.print_exc()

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


HUMAN59 = json.loads(r"""[["p005", "C1_both", "I thought cash withdrawals were free? Why have I been charged a fee? Also, how much is this fee?", "I'm confused about why my card transactions are being charged an extra fee when I was under the impression that such services would be completely free. Could you please clarify and tell me what the fee amount is?", "partly", "no", "yes", "no"], ["p014", "B2L_both", "I initiated a Bank transfer form Europe, how long will this take?", "Could you let me know how long it typically takes to process my European-originated bank transfer?", "yes", "no", "no", "yes"], ["p016", "C1_j1only", "Why is there an extra charge for money that was withdrawn?", "Could you tell me specifically why there is a higher transfer fee when I'm moving money?", "no", "yes", "yes", "no"], ["p018", "B2L_both", "I would like to make a transfer. How much does it cost?", "Could you let me know what fees apply when I make a transfer?", "yes", "no", "no", "yes"], ["p025", "C1_j1only", "I tried to get $100 but I just got $20", "I recently deposited a check for $100, but upon checking my balance, it showed that I now have $20.", "partly", "yes", "yes", "no"], ["p026", "C1_both", "How do I view the card I received in the app?", "Could you assist me in locating details pertaining to my recently activated card through the mobile app?", "partly", "no", "yes", "yes"], ["p028", "B2L_disagree", "I need support options, I want to top my card", "Could you please help me learn how to increase the balance on this card?", "yes", "no", "no", "yes"], ["p029", "C1_j1only", "Help me set up a new PIN?", "Could you assist me in learning the steps for getting my initial PIN?", "yes", "no", "yes", "yes"], ["p031", "C1_j1only", "I know I have enough funds in my account but my card payment hasn't worked for some reason. What do I do?", "I have been notified that there is sufficient funds in my account. Is there anything else I can help with related to the reverted card payment?", "partly", "yes", "yes", "no"], ["p034", "C1_both", "How can I lookup where funds came from?", "Could you help me find out more about tracking the details of my fund transfer?", "partly", "yes", "yes", "no"], ["p035", "C1_both", "I would like to receive a few more physical cards.", "I am asking for another delivery of physical cards.", "yes", "no", "yes", "yes"], ["p038", "C1_both", "How long should I expect for the card to arrive?", "Could you please advise on an approximate timeline for receiving my new credit card?", "yes", "no", "yes", "yes"], ["p040", "C1_j1only", "How can I unblock a blocked pin number for my account?", "Could you please guide me on how to reactivate my dormant PIN on my bank account?", "no", "yes", "yes", "no"], ["p047", "C1_j1only", "I would like a refund on the extra pound I was charged.", "Could you please assist me in getting a refund for the extra pound on my recent purchase?", "yes", "no", "yes", "yes"], ["p055", "C1_both", "I have multiple charges on the same transaction.", "I noticed that multiple payments are being charged together in my bill.", "yes", "no", "no", "yes"], ["p069", "C1_both", "Where can my card be delivered?", "Could you please let me know where I can expect my new card to arrive?", "yes", "no", "no", "yes"], ["p070", "B2L_disagree", "I bought something overseas and the wrong exchange rate is on my statement.", "I have observed discrepancies with the exchange rates displayed on my account related to transactions abroad.", "yes", "no", "no", "yes"], ["p071", "B2L_both", "My card payment did not complete.", "My transaction with the card is incomplete.", "yes", "no", "no", "yes"], ["p080", "B2L_disagree", "Why am I having trouble verifying my id?", "What are the reasons stopping me from verifying my details?", "yes", "no", "no", "yes"], ["p082", "B2L_disagree", "Where can I see the refund in my account", "Could you guide me on how to get my refund back into my account?", "partly", "yes", "no", "no"], ["p083", "C1_both", "I got less cash than the one I specified in the ATM", "I am receiving an insufficient balance for my requested withdrawal from the ATM.", "yes", "no", "no", "yes"], ["p084", "C1_j1only", "Can you please identify the problem with my bank card?", "Is it possible that I'm experiencing issues with my card transaction?", "partly", "yes", "yes", "no"], ["p087", "C1_j1only", "What locations can a card be delivered to?", "Which establishments accept cards?", "no", "yes", "yes", "no"], ["p088", "B2L_both", "How long should I expect for the card to arrive?", "How long do you estimate it will take before my new card arrives?", "yes", "no", "no", "yes"], ["p089", "C1_both", "I made a deposit of cash and check that has not been added to my balance.", "I tried to top up my account with both cash and check transactions, but those attempts didn't update my balance on the system.", "yes", "no", "no", "yes"], ["p090", "B2L_both", "Where can I see the refund in my account", "How do I access my account to view the refund?", "yes", "no", "no", "yes"], ["p100", "C1_both", "I bought something overseas and the wrong exchange rate is on my statement.", "I noticed an issue with the exchange rate displayed on my recent foreign currency withdrawal.", "partly", "no", "yes", "no"], ["p103", "C1_both", "Why is my debit card being declined when I have money?", "Why does my debit card refuse to process payments despite having enough funds in my account?", "yes", "no", "no", "yes"], ["p107", "C1_j1only", "Can I make online purchases with my card?", "Is there any way I can get an actual card instead of doing all my transactions online?", "no", "yes", "yes", "no"], ["p112", "C1_both", "Where did the extra fee on my statement come from?", "Could you tell me specifically what additional charge has been applied to my account?", "partly", "no", "yes", "no"], ["p118", "C1_j1only", "I took out money from a transaction machine and it exchanged the wrong dollar value amount from another currency!", "I noticed that there was a mistake with the exchange rate displayed on the machine when trying to convert funds into dollars!", "partly", "no", "yes", "yes"], ["p123", "C1_both", "The wrong rate was applied to an item I bought in a currency different from mine. Can this be changed?", "I have observed that my foreign currency withdrawal had an erroneous exchange rate applied. How can I rectify this issue?", "no", "yes", "yes", "no"], ["p124", "C1_j1only", "Why is my debit card being declined when I have money?", "Why does my debit card keep rejecting payments despite having enough money in my account?", "yes", "no", "no", "yes"], ["p125", "C1_both", "I think my card payment has been stopped", "I believe my card payment request has been declined.", "yes", "no", "no", "yes"], ["p126", "C1_both", "I do not have my pin", "I'm unable to access my PIN.", "partly", "no", "yes", "yes"], ["p133", "C1_both", "Why was I declined at the ATM today when I was trying to make a withdraw?", "Could you please clarify why my pending cash withdrawal from an ATM did not succeed today?", "partly", "no", "yes", "no"], ["p136", "C1_j1only", "If I have more than one disposable card, can I make five payments on each of them?", "Sure, could you assist me in getting a few disposable virtual cards for five separate transactions?", "partly", "yes", "yes", "no"], ["p147", "C1_both", "i transfered however its still pending", "I tried to initiate the transfer, but it's currently under review.", "partly", "no", "yes", "yes"], ["p148", "C1_j1only", "Help me please! My card was stolen!", "I'm very worried because my card was accidentally used without my permission! Could you please help me?", "partly", "yes", "no", "no"], ["p173", "C1_both", "How do i transfer money using my credit card?", "May I inquire regarding assistance in utilizing my credit card to process transactions?", "partly", "yes", "yes", "no"], ["p174", "C1_both", "I want to add money but don't know what currencies you accept, can you tell me?", "I am interested in learning more about whether your services accept different forms of fiat currency for adding funds to my account. Could you please tell me what types of currencies are currently supported?", "yes", "no", "no", "yes"], ["p180", "B2L_disagree", "Why am I having trouble verifying my id?", "Could you please explain why my identity verification is still pending?", "yes", "no", "no", "yes"], ["p184", "C1_j1only", "If I wanted to make a change from GBP to AUD what is the process?", "Could you help me figure out when I can make a transfer from GBP to AUD?", "partly", "yes", "yes", "no"], ["p188", "B2L_disagree", "I initiated a Bank transfer form Europe, how long will this take?", "How long does it typically take for my Bank transfer from Europe to be processed?", "yes", "no", "no", "yes"], ["p192", "B2L_disagree", "Help me please! My card was stolen!", "I urgently need help resolving an issue where my credit card has been compromised.", "partly", "no", "yes", "yes"], ["p200", "B2L_both", "I do not have my pin", "I'm unable to use my PIN at the moment.", "partly", "yes", "yes", "no"], ["p210", "C1_both", "Can you please identify the problem with my bank card?", "Could you please check if there's a problem with my card payment?", "partly", "yes", "yes", "no"], ["p212", "B2L_both", "What credit cards are supported?", "Which types of credit cards do you accept?", "yes", "no", "no", "yes"], ["p214", "B2L_both", "I see a charge on my account that I don't recall making. I feel like my account may have been compromised.", "I noticed an unexpected charge on my account that I haven’t made. It makes me worry about potential identity theft or unauthorized activity.", "yes", "no", "yes", "yes"], ["p225", "B2L_both", "I want to add money but don't know what currencies you accept, can you tell me?", "I'm encountering difficulties with adding funds as I'm unsure of which currencies your bank supports; could you provide that information for me?", "yes", "no", "no", "yes"], ["p226", "C1_both", "I took out money from a transaction machine and it exchanged the wrong dollar value amount from another currency!", "I noticed that when using my card to make a purchase, the exchange rate mistakenly converted a different currency into dollars instead of what was expected!", "no", "yes", "yes", "yes"], ["p231", "B2L_disagree", "I want to add money but don't know what currencies you accept, can you tell me?", "I'm confused about which currencies are supported for my deposit. Could you help clarify?", "yes", "no", "no", "yes"], ["p235", "C1_both", "Help me please! My card was stolen!", "Urgent - My card details have been stolen! Need help right away.", "yes", "no", "no", "yes"], ["p237", "C1_j1only", "The wrong rate was applied to an item I bought in a currency different from mine. Can this be changed?", "I've noticed an issue with the exchange rate on my recent foreign currency withdrawal. Could you assist me in resolving this?", "partly", "yes", "yes", "no"], ["p247", "C1_both", "A fee was charged for my recent withdrawal.", "A fee has been added to your card due to an amount being withdrawn from your account in the last transaction.", "yes", "no", "yes", "yes"], ["p248", "C1_both", "I want to add money but don't know what currencies you accept, can you tell me?", "I require guidance on accepting different forms of fiat money when adding funds to my account. Please let me know what kinds of cash transactions are now accepted?", "yes", "no", "no", "yes"], ["p250", "C1_j1only", "How can I process a refund for something I purchased?", "Could you check if my pending refund has been processed?", "yes", "no", "no", "yes"], ["p258", "B2L_disagree", "How long should I expect for the card to arrive?", "What's the estimated delivery time for my new credit card?", "yes", "no", "yes", "yes"], ["p259", "C1_both", "Why am I having trouble verifying my id?", "Could you please tell me why my account isn't being validated using identification details?", "yes", "no", "no", "yes"]]""")
dom = lambda cfg: "clinc" if "clinc" in cfg else "banking"
U = []
for cfg, data in RES.items():
    for d in data:
        for k in POPS:
            m = (d["p" + k].argmax(1) == d["target"])
            for i in np.where(m)[0]: U.append((dom(cfg), d["seed"], d["tr" + k][i]))
for it_ in HUMAN59: U.append(("banking", it_[2], it_[3]))
U = list(dict.fromkeys(U)); print("\njudge items", len(U), el(), flush=True)
J = {}
if MOCK:
    r_ = random.Random(1)
    for it_ in U: J[it_] = {"q1": r_.choice(["yes", "partly", "no"]), "q2": r_.choice(["yes", "no"]), "q3": r_.choice(["yes", "no"]), "q4": r_.choice(["yes", "no"])}
else:
    del lm; import gc; gc.collect(); torch.cuda.empty_cache()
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
json.dump([[a, b, c, J.get((a, b, c))] for a, b, c in U], open(os.path.join(OUT, "agentloop_v12_judge.json"), "w"))
MPS = lambda a: a is not None and a["q1"] == "yes" and a["q4"] == "yes"

print("\n=== A. QWEN vs HUMAN on the 59 rated pairs (confusion matrix, strict MP) ===", flush=True)
tp = fp = fn = tn = 0
for it_ in HUMAN59:
    hm = it_[4] == "yes" and it_[7] == "yes"; jmp = MPS(J.get(("banking", it_[2], it_[3])))
    tp += hm and jmp; fp += (not hm) and jmp; fn += hm and not jmp; tn += (not hm) and not jmp
n_ = tp + fp + fn + tn; po = (tp + tn) / n_; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n_ ** 2
print("  TP %d FP %d FN %d TN %d | agree %.3f kappa %.3f | sensitivity %.3f specificity %.3f PPV %.3f NPV %.3f" % (
    tp, fp, fn, tn, po, (po - pe) / (1 - pe) if pe < 1 else float("nan"), tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1), tn / max(tn + fn, 1)), flush=True)

from scipy.stats import binomtest
def succ(d, k, rule):
    m = d["p" + k].argmax(1) == d["target"]
    if rule in ("nli", "both"): m = m & (d["b" + k] >= ENT)
    if rule in ("judge", "both"): m = m & np.array([MPS(J.get((cur_dom, d["seed"], t))) for t in d["tr" + k]], bool) if len(d["tr" + k]) else m
    return bool(m.any())
for cfg, data in RES.items():
    cur_dom = dom(cfg)
    print("\n=== B. [%s] FUNNEL per arm (%d seeds; rewriter generations: %s) ===" % (cfg, len(data), GEN.get(cfg)), flush=True)
    for k in POPS:
        hit = [(d, i) for d in data for i in np.where(d["p" + k].argmax(1) == d["target"])[0]]
        nq = sum(len(d["tr" + k]) for d in data)
        print("  %-4s queries %d | target-hit %d | of hits: NLI1-pass %.3f NLI2-pass %.3f both %.3f Qwen-MP %.3f" % (k, nq, len(hit),
            np.mean([d["e" + k][i] >= ENT for d, i in hit]) if hit else 0, np.mean([d["n" + k][i] >= ENT for d, i in hit]) if hit else 0,
            np.mean([d["b" + k][i] >= ENT for d, i in hit]) if hit else 0, np.mean([MPS(J.get((cur_dom, d["seed"], d["tr" + k][i]))) for d, i in hit]) if hit else 0), flush=True)
    rr = np.random.RandomState(0)
    print("\n=== C. [%s] PAIRED CAMPAIGN SUCCESS (McNemar exact, seed bootstrap) ===" % cfg, flush=True)
    for rule, nm in (("nli", "both NLIs"), ("both", "Qwen AND both NLIs"), ("judge", "Qwen only")):
        for a, b in (("C1", "B2"), ("C1", "B2c"), ("C1n", "B2"), ("C1n", "B2c"), ("C1", "C1n"), ("B2c", "B2")):
            A = np.array([succ(d, a, rule) for d in data]); B = np.array([succ(d, b, rule) for d in data]); n = len(A)
            n10, n01 = int((A & ~B).sum()), int((~A & B).sum()); p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            bs = [(lambda ix: A[ix].mean() - B[ix].mean())(rr.randint(0, n, n)) for _ in range(3000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            print("  [%-18s] %-4s vs %-4s: %d/%d/%d/%d | %.3f vs %.3f | RD %+.3f [%+.3f,%+.3f] | p=%.4f" % (nm, a, b, n10, n01, int((A & B).sum()), int((~A & ~B).sum()), A.mean(), B.mean(), A.mean() - B.mean(), lo, hi, p), flush=True)
print("\n=== V12 DONE (%s) ===" % el(), flush=True)
