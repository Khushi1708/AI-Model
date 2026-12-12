# SE-EV: Detection of Hallucination in AI Models
**Semantic Entropy with Evidence-Based Verification** - B.Tech CSE-AI, Industrial Training II (BTAI-706)

This project implements the framework described in the project report: it asks an LLM the same question
several times, measures how much the *meanings* of the answers disagree (semantic entropy), and then
checks the dominant answer against evidence (retrieval) and simple rules (dates, numbers, entities,
false premises). The three signals are fused into one hallucination score.

```
Question -> N sampled answers -> embeddings -> semantic clusters -> semantic entropy
         -> claim extraction -> evidence retrieval -> rule checks -> combined score H -> verdict
```

## Quick start
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt                       # slim web app only: requirements.txt
streamlit run app.py                                    # web dashboard
python main.py -q "Who won the 2030 FIFA World Cup?"    # command line
python evaluate.py --csv data/sample_questions.csv      # baseline vs SE-EV (conditions C1-C6)
python -m unittest discover -s tests -v                 # 16 unit tests
```
No API key is needed: the default **Simulation** back-end runs fully offline. For real models copy
`.env.example` to `.env` and add `OPENAI_API_KEY`, `GEMINI_API_KEY` and/or `KIMI_API_KEY`
(or paste a key in the Streamlit sidebar). If a live call fails, the app falls back to the simulator and shows a warning.

## New web frontend
```bash
python webapp.py    # then open http://127.0.0.1:5000
```
A responsive chat-style UI (light/dark automatic): ask a question, get the answer, confidence, verdict, live web sources with links, and expandable claim checks. `webapp.py` is a small Flask API (`POST /api/ask`); the UI is one file, `static/index.html`. The Streamlit dashboard (`app.py`) still works for the detailed charts.

## Deploy to Vercel
1. Push the project to a GitHub repository (the `.env` file is git-ignored, so your keys stay private).
2. On vercel.com choose **Add New > Project**, import the repo, keep the framework preset as **Other**, and leave the build settings empty.
3. Under **Settings > Environment Variables** add at least one AI key (`GEMINI_API_KEY`, or `GROQ_API_KEY`, `KIMI_API_KEY`, `OPENAI_API_KEY`) and optionally `TAVILY_API_KEY` for better web search. Then **Deploy**.
4. Or use the CLI: `npm i -g vercel`, then `vercel` (preview) and `vercel --prod`.

Notes: online search works on Vercel (outbound internet is allowed). The deployed app uses 5 samples per question run in parallel (`SEEV_SAMPLES`), the offline hashing embedder (sentence-transformers is too big for Vercel), and a per-IP limit of 20 questions per 10 minutes (`RATE_LIMIT`). Anyone with your URL can spend your API quota, so keep the limit low or add Vercel password protection. Functions are capped at 60 seconds.

## Online mode (live web search)
Turn on **🌐 Answer using live web search** in the Streamlit sidebar (on by default), or add `--online` on the CLI:
```bash
python main.py -q "When did Chandrayaan-3 land on the Moon?" --online
python main.py -q "Who is the current RBI governor?" --online --mode openai
```
What happens for every question:
1. The question is searched on the web (`core/web_search.py`): Tavily if `TAVILY_API_KEY` is set, otherwise free Wikipedia + DuckDuckGo. No extra packages needed.
2. **With an LLM key** (OpenAI / Gemini / Kimi / Hugging Face): the model answers using only the retrieved snippets (grounded generation), N times, so semantic entropy still works.
3. **Without a key** (Simulation mode): the reply is extracted word-for-word from the best web results, so it cannot be invented. Entropy then measures agreement between web sources.
4. The web results become the evidence for verification (claim labels, rule checks, combined score H), and the sources are listed with links in the app.
5. If the internet is down, the app shows a warning and continues in offline mode.

Web evidence is checked lexically (like Wikipedia), so it can confirm a claim but not mark it contradicted.

## Project layout
| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (from the report, plus warnings, an "unverified" state and the SE-EV score panel) |
| `webapp.py`, `static/index.html` | Flask API + web frontend (`python webapp.py`) |
| `index.py`, `vercel.json`, `.vercelignore` | Vercel deployment (see below) |
| `main.py` | CLI version of the pipeline (from the report) |
| `evaluate.py` | Compares C1 SE-only, C2 retrieval-only, C3 rules-only, C4 SE+retrieval, C5 SE+rules, C6 full SE-EV with accuracy, precision, recall, F1, AUROC |
| `core/pipeline.py` | The 7-step pipeline and final report |
| `core/generator.py` | OpenAI / Gemini / Kimi (REST), Hugging Face (local) and offline simulator |
| `core/embedder.py` | sentence-transformers if installed, otherwise a hashing n-gram embedder; PCA for the 2-D plot |
| `core/clustering.py` | Semantic clustering: cosine similarity + entity/number/negation agreement |
| `core/entropy.py` | Discrete semantic entropy, normalisation, confidence |
| `core/web_search.py` | Online mode: live web search (Tavily / Wikipedia / DuckDuckGo) and extractive answers |
| `core/retriever.py`, `core/knowledge_base.py` | Evidence: 23-entry curated knowledge base, optional live Wikipedia lookup |
| `core/verifier.py` | Claim labelling (supported / contradicted / unverified), V_retrieval, combined score H |
| `core/rules.py` | Rule checks R1-R6 (year, number, entity, false premise, negation, unit) |
| `core/config.py` | alpha, beta, gamma, lambda, thresholds |
| `data/sample_questions.csv` | 27 demo questions in the layout of the Kaggle dataset |

## Formulas (as in the report)
* SE = - sum p_k ln p_k ; SE_norm = SE / ln(N) ; confidence = (1 - SE_norm) x 100 %
* V_retrieval = (N_contradicted + lambda x N_unverified) / N_claims
* V_rule = sum(w_j I_j) / sum(w_j) over the rules that are applicable
* H_combined = alpha x SE_norm + beta x V_retrieval + gamma x V_rule ; hallucination if H > tau_H
  (defaults alpha 0.4, beta 0.4, gamma 0.2, lambda 0.4, tau_H 0.35 - tune these on a development set)

## Using the Kaggle dataset
Download *Questions to Check Hallucination in AI Models*, then run
`python evaluate.py --csv path/to/file.csv --mode openai --samples 10`.
Column names are detected automatically. The retriever never reads the ground-truth column, so there is no label leakage.
Questions outside the 23-entry knowledge base get no evidence unless you add `--wikipedia`; extend
`core/knowledge_base.py` for better coverage.

## Honest limitations
* **Simulation mode is a demo.** Its answers are scripted; metrics from it show the code runs, not how well the method works. Report numbers only from real model runs.
* Clustering uses embeddings plus entity/number checks, not a full NLI model (the report suggests NLI as an option).
* Wikipedia evidence is checked lexically, so it can confirm a claim but never mark it contradicted; "unverified" does not mean false.
* The correctness label in `evaluate.py` is a heuristic match against the ground-truth text. Spot-check it by hand.
* Model names in the Streamlit dropdowns (e.g. `gemini-1.5-flash`) may be retired by the provider; edit the lists in `app.py` if a call fails.

## Query history in Firestore (optional)

1. Create a Firebase project, add a Firestore database (production mode, rules `allow read, write: if false;`).
2. Project settings > Service accounts > Generate new private key.
3. Add the JSON as the `FIREBASE_SERVICE_ACCOUNT` environment variable (Vercel > Settings > Environment Variables) and redeploy.

Without the variable the site keeps history in the browser (localStorage). The server never stores API keys.
