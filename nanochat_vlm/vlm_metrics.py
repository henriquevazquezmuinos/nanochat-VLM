"""Caption metrics: BLEU-4, CIDEr-D, and small diagnostics."""

import math
from collections import Counter


def _tokenize(text):
    return text.lower().split()


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu4(predictions, references, max_n=4):
    """Corpus BLEU-4. references is a list of reference lists per prediction."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    matches = [0] * max_n
    totals = [0] * max_n
    pred_len = 0
    ref_len = 0
    for prediction, refs in zip(predictions, references):
        pred_tokens = _tokenize(prediction)
        ref_tokens = [_tokenize(ref) for ref in refs]
        pred_len += len(pred_tokens)
        if ref_tokens:
            ref_len += min(
                (len(ref) for ref in ref_tokens),
                key=lambda length: (abs(length - len(pred_tokens)), length),
            )
        for n in range(1, max_n + 1):
            pred_ngrams = _ngrams(pred_tokens, n)
            max_ref_counts = Counter()
            for ref in ref_tokens:
                for gram, count in _ngrams(ref, n).items():
                    max_ref_counts[gram] = max(max_ref_counts[gram], count)
            matches[n - 1] += sum(
                min(count, max_ref_counts[gram]) for gram, count in pred_ngrams.items()
            )
            totals[n - 1] += max(0, len(pred_tokens) - n + 1)
    precisions = []
    for n in range(max_n):
        if totals[n] == 0 or matches[n] == 0:
            precisions.append(0.0)
        else:
            precisions.append(matches[n] / totals[n])
    if min(precisions) <= 0.0:
        return 0.0
    brevity = 1.0 if pred_len >= ref_len or pred_len == 0 else math.exp(1.0 - ref_len / pred_len)
    return brevity * math.exp(sum(math.log(p) for p in precisions) / max_n)


def sentence_bleu4(prediction, references):
    return corpus_bleu4([prediction], [references])


def _tfidf(ngrams, idf):
    return {
        gram: count * idf.get(gram, 0.0)
        for gram, count in ngrams.items()
    }


def _cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(gram, 0.0) for gram, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def cider_d(predictions, references, max_n=4, sigma=6.0):
    """CIDEr-D with corpus document frequency and length penalty."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    reference_sentences = [ref for refs in references for ref in refs]
    num_documents = len(reference_sentences)
    if num_documents == 0:
        return 0.0

    document_frequency = [Counter() for _ in range(max_n)]
    for reference in reference_sentences:
        tokens = _tokenize(reference)
        for n in range(1, max_n + 1):
            for gram in set(_ngrams(tokens, n)):
                document_frequency[n - 1][gram] += 1
    idf = [
        {
            gram: math.log((num_documents + 1.0) / (count + 1.0)) + 1.0
            for gram, count in document_frequency[n].items()
        }
        for n in range(max_n)
    ]

    scores = []
    for prediction, refs in zip(predictions, references):
        pred_tokens = _tokenize(prediction)
        pred_vectors = [
            _tfidf(_ngrams(pred_tokens, n), idf[n - 1])
            for n in range(1, max_n + 1)
        ]
        ref_scores = []
        for reference in refs:
            ref_tokens = _tokenize(reference)
            ref_vectors = [
                _tfidf(_ngrams(ref_tokens, n), idf[n - 1])
                for n in range(1, max_n + 1)
            ]
            similarity = sum(
                _cosine(pred_vectors[i], ref_vectors[i]) for i in range(max_n)
            ) / max_n
            penalty = math.exp(
                -((len(ref_tokens) - len(pred_tokens)) ** 2) / (2.0 * sigma ** 2)
            )
            ref_scores.append(similarity * penalty)
        scores.append(sum(ref_scores) / len(ref_scores) if ref_scores else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def exact_match(predictions, references):
    matches = 0
    for prediction, refs in zip(predictions, references):
        normalized = " ".join(_tokenize(prediction))
        if any(normalized == " ".join(_tokenize(ref)) for ref in refs):
            matches += 1
    return matches / max(1, len(predictions))


def empty_rate(predictions):
    if not predictions:
        return 0.0
    return sum(1 for prediction in predictions if not prediction.strip()) / len(predictions)


def repetition_rate(predictions, n=3):
    if not predictions:
        return 0.0
    repeated = 0
    for prediction in predictions:
        tokens = _tokenize(prediction)
        grams = _ngrams(tokens, n)
        if any(count > 1 for count in grams.values()):
            repeated += 1
    return repeated / len(predictions)


def compute_caption_metrics(predictions, references, names=("bleu4", "cider")):
    results = {}
    for name in names:
        if name == "bleu4":
            results["bleu4"] = corpus_bleu4(predictions, references)
        elif name == "cider":
            results["cider"] = cider_d(predictions, references)
        elif name == "exact_match":
            results["exact_match"] = exact_match(predictions, references)
        else:
            raise ValueError(f"Unknown caption metric: {name}")
    results["empty_rate"] = empty_rate(predictions)
    results["repetition_rate"] = repetition_rate(predictions)
    return results
