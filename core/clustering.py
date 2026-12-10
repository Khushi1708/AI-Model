"""Semantic clustering of sampled answers (Step 3-4 of the pipeline).

Two answers join the same cluster when they are *semantically equivalent*:
  * cosine similarity of their embeddings reaches the merge threshold, AND
  * they do not disagree on key facts (named entities, numbers, negation).

The second condition is a lightweight stand-in for bidirectional entailment, and
stops answers such as "Canberra" / "Sydney" from merging just because they share
most of their wording.
"""
import re

import numpy as np
from .embedder import TextEmbedder
from .text_utils import extract_entities, extract_numbers, has_negation


# Numbers only separate two answers when the question actually asks for a number or date.
# Otherwise "founded in 1908" vs "founded in 1913" are incidental details, not different answers.
NUMERIC_Q = re.compile(r"\b(when|what year|which year|what date|how many|how much|how long|how far|how old|how tall|"
                       r"how high|how big|population|date|year|age|percent|percentage|price|cost|distance|speed|"
                       r"height|weight|number of)\b", re.I)


class SemanticClusterer:
    def __init__(self, embedder: TextEmbedder, similarity_threshold: float = 0.75):
        self.embedder = embedder
        self.threshold = similarity_threshold

    @staticmethod
    def _entity_overlap(a: set, b: set) -> float:
        if not a or not b:
            return 1.0  # nothing to compare
        return len(a & b) / min(len(a), len(b))

    def _compatible(self, fa: dict, fb: dict) -> bool:
        if fa["nums"] and fb["nums"] and fa["nums"].isdisjoint(fb["nums"]):
            return False
        # two answers that name entities but share none of them give different answers (Canberra vs Sydney);
        # sharing at least one is enough, extra detail in a longer answer is not a disagreement
        if fa["ents"] and fb["ents"] and not (fa["ents"] & fb["ents"]):
            return False
        if fa["neg"] != fb["neg"]:
            return False
        return True

    @staticmethod
    def _entity_jaccard(fa, fb):
        a, b = fa["ents"] | fa["nums"], fb["ents"] | fb["nums"]
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def cluster(self, responses, question: str = ""):
        n = len(responses)
        emb = self.embedder.embed(responses)
        sim = self.embedder.cosine_matrix(emb)
        numeric_q = bool(NUMERIC_Q.search(question or ""))
        feats = [
            {"ents": extract_entities(r, question),
             "nums": (extract_numbers(r) - extract_numbers(question)) if numeric_q else set(),
             "neg": has_negation(r)}
            for r in responses
        ]

        labels = [-1] * n
        members = []  # list of lists of indices
        for i in range(n):
            best, best_score = -1, -1.0
            for cid, idxs in enumerate(members):
                if not all(self._compatible(feats[i], feats[j]) for j in idxs):
                    continue
                mean_sim = float(np.mean([sim[i, j] for j in idxs]))
                # same key fact(s) as every member of the cluster -> same answer, however it is worded
                fi = feats[i]["ents"] | feats[i]["nums"]
                ent_bonus_ok = bool(fi) and all(fi & (feats[j]["ents"] | feats[j]["nums"]) for j in idxs)
                if mean_sim >= self.threshold or ent_bonus_ok:
                    score = mean_sim + (0.2 if ent_bonus_ok else 0)
                    if score > best_score:
                        best, best_score = cid, score
            if best == -1:
                members.append([i])
                labels[i] = len(members) - 1
            else:
                members[best].append(i)
                labels[i] = best

        clusters = {cid: idxs for cid, idxs in enumerate(members)}
        probs = {cid: len(idxs) / n for cid, idxs in clusters.items()}
        reps = {}
        for cid, idxs in clusters.items():
            if len(idxs) == 1:
                reps[cid] = responses[idxs[0]]
            else:
                scores = [np.mean([sim[i, j] for j in idxs]) for i in idxs]
                reps[cid] = responses[idxs[int(np.argmax(scores))]]
        return {
            "clusters": clusters,
            "cluster_probabilities": probs,
            "cluster_representatives": reps,
            "cluster_labels": labels,
            "similarity_matrix": sim,
            "coords_2d": TextEmbedder.pca_2d(emb),
            "embedding_backend": self.embedder.backend,
        }
