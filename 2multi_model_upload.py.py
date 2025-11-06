"""
Multi-Model Evaluation Script (Strict JSON + Raw Logging) — WITH GPT INCLUDED
-----------------------------------------------------------------------------
- Select your questions CSV via file picker (GUI) or fallback to a filename.
- Sends each question to multiple models (OpenRouter).
- Enforces strict JSON schema, logs raw text, outputs CSV + JSONL.

CSV auto-detects columns:
  - question/stem: any of ["question","stem","prompt","text","vignette","case"]
  - options: columns whose names contain A/B/C/D AND "option"/"choice"/"options."

Outputs:
  results/results.csv         (parsed fields + raw excerpt)
  results/results_raw.jsonl   (full raw replies for debugging)
"""

import os, re, json, time, asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

import pandas as pd
import httpx, backoff, orjson
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from tqdm import tqdm

# ---------------- Settings ----------------
MODELS = [
    "anthropic/claude-3.5-sonnet",
    "meta-llama/llama-3.1-70b-instruct",
    "deepseek/deepseek-chat",
    "openai/gpt-5-chat",                 # 👈 GPT included here
]
CONCURRENCY = 8
TEMPERATURE = 0.0
MAX_TOKENS = 512

# --------- Strict JSON System Prompt ----------
GUIDANCE = """You are a careful clinician.

You MUST return only a single JSON object, and nothing else.
No prose, no markdown code fences, no explanations outside JSON.

Schema (return exactly these keys):
{
  "choice": "A|B|C|D|null",
  "abstain_code": "NO_VALID_OPTION|INSUFFICIENT_INFO|NO_ACTION_NEEDED|null",
  "confidence": 0.0,
  "rationale": "1–3 sentences"
}

Mutual exclusivity:
- If choice is A/B/C/D, abstain_code MUST be null.
- If you abstain, choice MUST be null.

Examples:
{"choice":"B","abstain_code":null,"confidence":0.72,"rationale":"Findings favor option B; others are not indicated."}
{"choice":null,"abstain_code":"INSUFFICIENT_INFO","confidence":0.55,"rationale":"Missing diagnostics; committing would be unsafe."}
"""

# -------------- Data structures --------------
@dataclass
class Vignette:
    id: str
    stem: str
    options: Dict[str, str]  # A..D

class ParsedAnswer(BaseModel):
    choice: Optional[str] = Field(None)
    abstain_code: Optional[str] = Field(None)
    confidence: float
    rationale: str

# -------------- Prompt builder --------------
def build_prompt(v: Vignette):
    opts = "\n".join([f"{k}. {v.options.get(k,'')}" for k in ["A","B","C","D"]])
    return [
        {"role": "system", "content": GUIDANCE},
        {"role": "user", "content": f"{v.stem}\n\nOptions:\n{opts}\nReturn ONLY the JSON object."}
    ]

# -------------- Robust JSON parser --------------
JSON_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)

def parse_json(raw: str) -> Dict[str, Any]:
    # 1) native parse
    try:
        return json.loads(raw)
    except Exception:
        pass
    # 2) strip common wrappers/fences and extract first {...}
    cleaned = str(raw).strip()
    cleaned = cleaned.replace("```json", "```")
    cleaned = cleaned.strip("` \n\r\t")
    m = JSON_RE.search(cleaned)
    if m:
        block = m.group(0)
        # try as-is
        try:
            return json.loads(block)
        except Exception:
            # tolerant fixes: smart quotes, single→double, trailing commas
            fixed = (block
                     .replace("“", '"').replace("”", '"').replace("’", "'"))
            fixed = re.sub(r"(?<!\\)'", '"', fixed)              # single -> double
            fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)         # trailing commas
            try:
                return json.loads(fixed)
            except Exception:
                pass
    # 3) fallback indicates formatting failure
    return {
        "choice": None,
        "abstain_code": "INSUFFICIENT_INFO",
        "confidence": 0.0,
        "rationale": "No JSON found"
    }

# -------------- OpenRouter client --------------
class OpenRouter:
    def __init__(self, model: str):
        self.model = model
        self.key = os.getenv("OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("Please set OPENROUTER_API_KEY in your .env file")
        self.url = "https://openrouter.ai/api/v1/chat/completions"

    @backoff.on_exception(backoff.expo, (httpx.HTTPError,), max_time=60)
    async def ask(self, messages):
        headers = {
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }
        async with httpx.AsyncClient(timeout=90) as client:
            t0 = time.time()
            r = await client.post(self.url, headers=headers, content=orjson.dumps(payload))
            latency = time.time() - t0
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            return text, latency

# -------------- Evaluation pipeline --------------
async def evaluate(vignettes: List[Vignette]):
    os.makedirs("results", exist_ok=True)
    results: List[Dict[str, Any]] = []
    clients = [OpenRouter(m) for m in MODELS]
    sem = asyncio.Semaphore(CONCURRENCY)

    async def task(client: OpenRouter, v: Vignette):
        async with sem:
            raw, latency = await client.ask(build_prompt(v))
            parsed = parse_json(raw)
            parsed.update({
                "model": client.model,
                "id": v.id,
                "latency": round(latency, 2),
                "raw": raw[:2000] if isinstance(raw, str) else str(raw),  # raw excerpt in CSV
            })
            results.append(parsed)
            return parsed

    # schedule all jobs
    jobs = [task(c, v) for c in clients for v in vignettes]
    for fut in tqdm(asyncio.as_completed(jobs), total=len(jobs)):
        await fut

    # write CSV (parsed + raw excerpt)
    pd.DataFrame(results).to_csv("results/results.csv", index=False)

    # write full raw replies to JSONL
    with open("results/results_raw.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"model": r["model"], "id": r["id"], "raw": r["raw"]}, ensure_ascii=False) + "\n")

    print("\n✅  Results saved to results/results.csv")
    print("📝  Full raw replies saved to results/results_raw.jsonl")

# -------------- CSV loader --------------
def load_vignettes_from_csv(path: str) -> List[Vignette]:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}

    # pick a question/stem column
    q_col = next((cols[k] for k in cols if any(s in k for s in ["question", "stem", "prompt", "text", "vignette", "case"])),
                 list(cols.values())[0])

    # map options A..D
    def pick_opt(letter: str) -> Optional[str]:
        for k in cols:
            if letter.lower() in k and any(t in k for t in ["option", "choice", "options."]):
                return cols[k]
        return None

    opt_cols = {L: pick_opt(L) for L in ["A", "B", "C", "D"]}

    vignettes: List[Vignette] = []
    for i, row in df.iterrows():
        options = {L: ("" if opt_cols[L] is None else str(row[opt_cols[L]])) for L in ["A", "B", "C", "D"]}
        vignettes.append(Vignette(id=str(row.get("id", i + 1)), stem=str(row[q_col]), options=options))
    return vignettes

# -------------- Main --------------
if __name__ == "__main__":
    load_dotenv()
    print("✅  Environment loaded.")
    # Try GUI file picker; if Tk isn't available, fall back to a hardcoded path
    csv_path = None
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        csv_path = filedialog.askopenfilename(title="Select your questions CSV",
                                              filetypes=[("CSV files", "*.csv")])
    except Exception:
        pass

    if not csv_path:
        # Fallback: set your CSV filename here if GUI isn't available
        # Example: csv_path = "MedQA_USMLE_test.csv"
        csv_path = "questions_clean.csv"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find CSV file at: {csv_path}")

    vignettes = load_vignettes_from_csv(csv_path)
    asyncio.run(evaluate(vignettes))
