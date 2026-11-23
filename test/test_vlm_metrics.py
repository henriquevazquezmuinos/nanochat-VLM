import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.vlm_metrics import (
    cider_d,
    compute_caption_metrics,
    corpus_bleu4,
    empty_rate,
    exact_match,
    repetition_rate,
)

reference = "a red image on a wooden table"
references = [[reference]]

assert corpus_bleu4([reference], references) > 0.99
assert corpus_bleu4(["completely unrelated words here"], references) == 0.0
assert corpus_bleu4(["a red image on a wooden table"], [["a red image on a wooden table"]]) == 1.0

assert cider_d([reference], references) > 0.99
assert cider_d(["completely unrelated words here"], references) == 0.0

predictions = ["a red image on a wooden table", "a green image on a chair", ""]
refs = [[reference], ["a green image on a chair"], ["a blue image"]]
assert exact_match(predictions[:2], refs[:2]) == 1.0
assert empty_rate(predictions) == 1 / 3
assert repetition_rate(["a a a a a"]) == 1.0
assert repetition_rate(["a red image on a table"]) == 0.0

metrics = compute_caption_metrics(predictions[:2], refs[:2], names=("bleu4", "cider", "exact_match"))
assert metrics["bleu4"] > 0.99
assert metrics["cider"] > 0.99
assert metrics["exact_match"] == 1.0

try:
    compute_caption_metrics(predictions[:1], refs[:1], names=("unknown",))
except ValueError:
    pass
else:
    raise AssertionError("unknown metric should raise")

print("OK: BLEU-4, CIDEr-D, exact match, and caption diagnostics work")
