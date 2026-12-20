# Syllabus Field Detector: rules vs. LLM

Reproduces and extends the rule-based detectors I built for a 19-field syllabus analyzer
(UNH team capstone, Spring 2026, [UNHM-TEAM-PROJECT/Spring2026-NEXUS](https://github.com/UNHM-TEAM-PROJECT/Spring2026-NEXUS)),
then asks a practical question: **where does a local LLM beat hand-written rules, and where is it just slower?**

*I built the instructor and deadline-policy detectors in the capstone; error analysis raised deadline-policy F1
from 70.6% to 92.7%.*

## Results so far (rules baseline, reproduced)

Scored with the capstone's own comparators on its **310 hand-labelled syllabi**, split 50/50 into dev/test by a
hash of the file name so the split is stable:

| Split | Syllabi | Micro-F1 |
|---|---:|---:|
| dev | 168 | 93.4% |
| test | 142 | 92.4% |
| **all** | **310** | **92.9%** |

Weakest fields on test (where an LLM has the most room to help): preferred contact method 80.0%,
office phone 84.5%, instructor department 88.1%, office address 88.9%.

## In progress: LLM and hybrid

`src/llm_extract.py` runs a local model over each syllabus with a **grounding guard** (every extracted value must
appear in the document, otherwise it is dropped) and JSON parsing that salvages truncated output. The **hybrid**
picks rules or LLM per field using **dev only**, and is reported on test. The LLM run has not been done yet, so no
LLM numbers are claimed here.

## Run it

```bash
scripts/fetch_data.sh            # clones the capstone repo at a pinned commit into vendor/ (git-ignored)
python src/evaluate.py           # extract (cached) + score -> results/metrics.json
python -m pytest -q
```

**Data privacy.** The syllabi are real course documents with instructors' contact details. They are downloaded for
local evaluation only and never redistributed: `vendor/` and `cache/` are git-ignored, and `results/metrics.json`
holds aggregate numbers only.

MIT License.
