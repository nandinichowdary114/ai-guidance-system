"""
Gemma4 proxy for the standalone CodeTutor app.

The browser cannot call the Gemma LLM gateway directly (cross-origin + the API
key must stay secret). This module forwards the request server-to-server and
returns a clean JSON payload the frontend expects.
"""
import os
import json
import re

import requests
from dotenv import load_dotenv

load_dotenv()

GEMMA_BASE_URL = os.getenv("GEMMA_BASE_URL", "https://llm.codegnan.ai/v1")
GEMMA_MODEL = os.getenv("GEMMA_MODEL", "gemma4")
GEMMA_API_KEY = os.getenv("GEMMA_API_KEY", "")

SYSTEM_PROMPT = (
    "You are an expert programming tutor. Choose the single most appropriate "
    "language for the user's request. If it is a UI/frontend task use \"html\" "
    "and put a full self-contained HTML document (with inline <style> and "
    "<script>) in \"code\". For backend/algorithm tasks use \"java\", "
    "\"python\", or \"cpp\" and provide a complete, runnable program in "
    "\"code\".\n"
    "The \"code\" field is the CORRECT reference solution.\n"
    "IMPORTANT formatting rules:\n"
    "- \"explanation\" must be only 1-2 short sentences of intro. Do NOT put "
    "numbered steps inside explanation.\n"
    "- \"steps\" MUST be a non-empty JSON array of 4 to 8 OBJECTS, in order. "
    "Each object has four keys: \"title\" (a short step name), \"detail\" (ONE "
    "short intro sentence describing the step), \"code\" (the EXACT code snippet "
    "for THIS step only, taken verbatim from the full solution), and \"bullets\".\n"
    "- \"bullets\" MUST be a JSON array of 2 to 5 short strings. Each bullet "
    "explains ONE specific line or element from this step's code, in the SAME "
    "style as documentation. Start each bullet by quoting the exact code token "
    "it describes, then explain it in simple beginner words. Example bullets: "
    "\"class Dog: creates a class named Dog, which acts as a blueprint for dog "
    "objects.\", \"__init__() is a constructor that runs automatically when a "
    "new object is created.\". Refer to the real names in the snippet. Avoid "
    "jargon; explain any technical term in plain words.\n"
    "Respond with ONLY a JSON object of this exact shape (no markdown fences):\n"
    '{ "language": "python", '
    '"explanation": "1-2 sentence intro only", '
    '"steps": ['
    '{ "title": "Creating a Class", '
    '"detail": "Here, the class keyword indicates that we are creating a class followed by the name of the class.", '
    '"code": "class Dog:\\n    species = \\"Canine\\"\\n    def __init__(self, name, age):\\n        self.name = name\\n        self.age = age", '
    '"bullets": ['
    '"class Dog: creates a class named Dog, which acts as a blueprint for dog objects.", '
    '"species is a class attribute, meaning it is shared by all instances of the class.", '
    '"__init__() is a constructor method that runs automatically when a new object is created. It is used to initialize object data.", '
    '"self refers to the current object, allowing each object to store and access its own data.", '
    '"self.name and self.age are instance attributes, unique to each Dog object."'
    '] }'
    '], '
    '"code": "Raw correct full solution code", '
    '"expected_output": "System console output text block" }'
)


def _extract_json(raw):
    """Pull a JSON object out of the model response, tolerating code fences."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        pass

    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except (ValueError, TypeError):
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except (ValueError, TypeError):
            return None
    return None


def _call_gemma(system_msg, user_msg, temperature=0.3):
    """Shared Gemma4 chat-completions call. Returns (parsed_json | None, error | None)."""
    if not GEMMA_API_KEY:
        return None, "GEMMA_API_KEY is not configured on the server."

    payload = {
        "model": GEMMA_MODEL,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GEMMA_API_KEY}",
    }

    try:
        resp = requests.post(
            f"{GEMMA_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=240,
        )
    except requests.RequestException as exc:
        return None, f"Upstream request failed: {exc}"

    if resp.status_code != 200:
        return None, f"Gemma API error {resp.status_code}: {resp.text[:200]}"

    try:
        raw = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None, "Unexpected response shape from Gemma."

    return _extract_json(raw), None


def _normalize_step_objects(raw_steps):
    """Coerce model output into a list of {title, detail, code, bullets} dicts."""
    if not isinstance(raw_steps, list):
        return []

    out = []
    for i, item in enumerate(raw_steps):
        if isinstance(item, dict):
            title = str(item.get("title") or item.get("label") or f"Step {i + 1}").strip()
            detail = str(
                item.get("detail") or item.get("description") or item.get("text") or ""
            ).strip()
            code = str(item.get("code") or item.get("code_snippet") or "").strip()
            raw_bullets = item.get("bullets") or item.get("points") or []
            if isinstance(raw_bullets, list):
                bullets = [str(b).strip() for b in raw_bullets if str(b).strip()]
            elif raw_bullets:
                bullets = [str(raw_bullets).strip()]
            else:
                bullets = []
            if detail or code or bullets:
                out.append({"title": title, "detail": detail, "code": code, "bullets": bullets})
        elif isinstance(item, str) and item.strip():
            out.append({"title": f"Step {i + 1}", "detail": item.strip(), "code": "", "bullets": []})
    return out


def _fallback_code_steps(code, language):
    """Local fallback: one step per meaningful code block when Gemma omits detail."""
    lang = str(language or "").lower()
    lines = str(code or "").splitlines()
    blocks = []
    buf = []

    def flush():
        if not buf:
            return
        snippet = "\n".join(buf).strip()
        if snippet:
            blocks.append(snippet)
        buf.clear()

    for line in lines:
        s = line.rstrip()
        stripped = s.strip()
        if not stripped:
            flush()
            continue
        if lang in ("python", "py"):
            if buf and (
                stripped.startswith(("def ", "class ", "for ", "while ", "if __name__"))
                or (not line.startswith((" ", "\t")) and stripped.startswith(("for ", "while ", "if ")))
            ):
                flush()
        elif stripped.startswith(("void ", "int ", "public ", "class ", "for ", "while ", "#include")):
            if buf and len(buf) > 2:
                flush()
        buf.append(s)
    flush()

    steps = []
    for i, block in enumerate(blocks[:10]):
        first = block.splitlines()[0].strip()
        label = first[:60] + ("..." if len(first) > 60 else "")
        steps.append({
            "title": f"Step {i + 1}: {label}",
            "detail": "This block runs as part of the program. Review the code snippet and trace variables and conditions line by line.",
            "code": block,
            "bullets": [],
        })
    return steps


def generate_lesson(topic, lang_hint=""):
    """Generate a step-by-step lesson. Returns (payload_dict, status_code)."""
    if not GEMMA_API_KEY:
        return {"error": "GEMMA_API_KEY is not configured on the server."}, 500

    topic = (topic or "").strip()
    lang_hint = (lang_hint or "").strip().lower()
    if not topic:
        return {"error": "Missing 'topic' in request body."}, 400

    user_msg = topic
    if lang_hint and lang_hint != "auto":
        user_msg = (
            f"{topic}\n\nIMPORTANT: The learner has selected the "
            f"\"{lang_hint}\" language. You MUST set \"language\" to "
            f"\"{lang_hint}\" and write all code/steps in {lang_hint}. "
            "Do not choose any other language."
        )

    parsed, err = _call_gemma(SYSTEM_PROMPT, user_msg, temperature=0.4)
    if err:
        return {"error": err}, 502
    if not parsed:
        return {"error": "Could not parse JSON from the model."}, 502

    language = str(parsed.get("language", "html")).lower()
    explanation = parsed.get("explanation", "")
    code = parsed.get("code", "")

    steps = _normalize_step_objects(parsed.get("steps", []))
    if len(steps) < 3:
        steps = _fallback_code_steps(code, language)

    return {
        "language": language,
        "explanation": explanation,
        "steps": steps,
        "code": code,
        "html": str(parsed.get("html", "")),
        "css": str(parsed.get("css", "")),
        "js": str(parsed.get("js", "")),
        "expected_output": parsed.get("expected_output", ""),
    }, 200
