"""Local-LLM syllabus field extractor (Llama-3.2-3B-Instruct, 4-bit, MLX).

Everything runs on the laptop: syllabi contain instructors' contact details,
so no text is sent to a hosted API.

Pipeline per document:
  1. split the text into overlapping line windows;
  2. for each field group, keep the windows that score highest on that
     group's keywords (the header is always kept), up to a character budget,
     so the prompt stays short;
  3. ask the model for JSON with exactly that group's fields;
  4. grounding guard: every extracted span must actually occur in the
     document (normalised, fuzzy); anything that does not is set to
     "Missing" and counted as a blocked hallucination.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
WINDOW, STRIDE, HEADER_CHARS = 14, 7, 1500

# Field instructions paraphrase the team's labelling guide (businesslogic_groundtruth.md).
GROUPS = {
    "instructor": {
        "budget": 3200,
        "keywords": r"instructor|professor|lecturer|faculty|department|dept|office|hours|phone|tel|email|e-mail|@|contact|reach|respond|response|reply|within \d+|business days|appointment",
        "fields": {
            "instructor_name": "full name of the course instructor (not a TA)",
            "instructor_title": "instructor's academic title exactly as written, e.g. 'Professor', 'Lecturer', 'Adjunct Faculty'",
            "instructor_department": "the instructor's academic department only",
            "email": "instructor email address",
            "office_phone": "instructor phone number",
            "office_address": "instructor office location/room (not the classroom)",
            "office_hours": "office hours as written, including days and times or 'by appointment'",
            "preferred_contact_method": "ONLY if the syllabus explicitly states a preferred way to contact the instructor, copy that phrase; a bare email address is not a preference",
            "response_time": "statement of how quickly the instructor replies, e.g. 'within 24 hours'",
        },
    },
    "course": {
        "budget": 2600,
        "keywords": r"credit|cr\.|room|hall|building|location|zoom|online|in-person|in person|hybrid|asynchronous|synchronous|meet|hours per week|workload|expect to spend|time commitment",
        "fields": {
            "modality": "one of: In-Person, Online, Hybrid, Asynchronous Online. Hybrid only if both in-person and online parts are required",
            "class_location": "explicit class room/building or named online platform; Missing if TBD or not stated",
            "credit_hour": "number of credits, digits only",
            "workload": "course-specific statement of expected hours of work; NOT the generic university credit-hour policy",
        },
    },
    "grading": {
        "budget": 3600,
        "keywords": r"grade|grading|%|percent|points|late|deadline|extension|make-?up|penalt|due|submit|submission|canvas|mycourses|assignment|homework|project|quiz|exam|paper|A-|B\+",
        "fields": {
            "final_grade_scale": "the letter-grade scale as written, e.g. 'A 93-100 A- 90-92 ...'",
            "grading_process": "the grading components with their weights, e.g. 'Homework 30% Exams 40% ...'",
            "assignment_types_title": "the heading of the section that describes the kinds of assignments",
            "deadline_expectations_title": "the heading (or, if there is no heading, the first sentence) of the late/missed work policy",
            "assignment_delivery": "the platform where students submit work, only if submission there is stated explicitly (e.g. 'Canvas', 'MyCourses')",
        },
    },
    "outcomes": {
        "budget": 1800,
        "keywords": r"learning outcome|learning objective|course objective|students will be able|upon completion|by the end of",
        "fields": {"SLOs": "'Present' if the syllabus lists student learning outcomes/objectives, else 'Missing'"},
    },
}
NOT_EXTRACTIVE = {"modality", "SLOs", "credit_hour"}
MISSING = "Missing"


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w@.%:/-]+", " ", str(s).lower()).split())


def grounded(value: str, doc_norm: str) -> bool:
    """True if the value (or 85% of its tokens, in order-insensitive form) appears in the document."""
    v = norm(value)
    if not v or v in doc_norm:
        return True
    toks = v.split()
    if len(toks) <= 2:
        return SequenceMatcher(None, v, doc_norm).find_longest_match(0, len(v), 0, len(doc_norm)).size >= 0.85 * len(v)
    doc_toks = set(doc_norm.split())
    return sum(t in doc_toks for t in toks) / len(toks) >= 0.85


def select_context(text: str, keywords: str, budget: int) -> str:
    lines = [l for l in text.splitlines() if l.strip()]
    rx = re.compile(keywords, re.I)
    wins = []
    for s in range(0, max(1, len(lines)), STRIDE):
        chunk = lines[s: s + WINDOW]
        wins.append((len(rx.findall("\n".join(chunk))), s, chunk))
    keep, used = set(), 0
    for score, s, chunk in sorted(wins, key=lambda w: (-w[0], w[1])):
        if score == 0 or used >= budget:
            break
        new = [i for i in range(s, s + len(chunk)) if i not in keep]
        keep.update(new)
        used += sum(len(lines[i]) for i in new)
    header = text[:HEADER_CHARS]
    body = "\n".join(lines[i] for i in sorted(keep))[: budget]
    return f"{header}\n...\n{body}"


def build_prompt(group: dict, context: str) -> str:
    spec = "\n".join(f'- "{k}": {v}' for k, v in group["fields"].items())
    return (
        "Extract fields from this course syllabus excerpt. Copy values verbatim from the text. "
        f'If a field is not stated, use "{MISSING}". Reply with one JSON object and nothing else.\n\n'
        f"Fields:\n{spec}\n\nSyllabus excerpt:\n\"\"\"\n{context}\n\"\"\""
    )


def parse_json(text: str, keys) -> dict:
    m = re.search(r"\{.*\}", text, re.S) or re.search(r"\{.*", text, re.S)   # 2nd: output cut off
    out = {}
    if m:
        try:
            out = json.loads(m.group(0))
        except json.JSONDecodeError:
            for k in keys:   # tolerate a truncated/invalid object: salvage "key": "value" pairs
                mm = re.search(rf'"{k}"\s*:\s*"((?:[^"\\]|\\.)*)"', m.group(0))
                if mm:
                    out[k] = mm.group(1)
    res = {}
    for k in keys:
        v = out.get(k, MISSING)
        if isinstance(v, list):
            v = "; ".join(map(str, v))
        v = str(v).strip() if v is not None else MISSING
        res[k] = v or MISSING
    return res


@dataclass
class Extraction:
    fields: dict
    blocked: dict = field(default_factory=dict)   # field -> ungrounded value the guard removed
    seconds: float = 0.0


class LLMExtractor:
    def __init__(self, model: str = MODEL):
        from mlx_lm import load
        self.model, self.tok = load(model)

    def _ask(self, prompt: str, max_tokens: int) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        chat = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tok, chat, max_tokens=max_tokens, sampler=make_sampler(temp=0.0))

    def extract(self, text: str) -> Extraction:
        import time
        t0, fields, blocked = time.time(), {}, {}
        doc_norm = norm(text)
        for name, g in GROUPS.items():
            ctx = select_context(text, g["keywords"], g["budget"])
            raw = self._ask(build_prompt(g, ctx), 450 if name == "grading" else 260)
            for k, v in parse_json(raw, g["fields"]).items():
                if v != MISSING and k not in NOT_EXTRACTIVE and not grounded(v, doc_norm):
                    blocked[k], v = v, MISSING
                fields[k] = v
        return Extraction(fields, blocked, round(time.time() - t0, 2))
