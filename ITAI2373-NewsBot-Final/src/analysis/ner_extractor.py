"""Named entity recognition and entity-relationship mapping (Module A).

* ``extract_entities`` — spaCy NER (PERSON, ORG, GPE, LOC, DATE, MONEY, EVENT,
  PRODUCT, NORP) with a capitalization-based fallback when spaCy is missing.
* ``extract_relationships`` — dependency-based subject-verb-object triples
  between entities plus appositive roles ("Tim Cook, chief executive of Apple").
  These are *candidate* relations, not verified facts (midterm limitation kept).
* ``build_knowledge_graph`` — networkx graph of entity co-occurrence and
  extracted relations across articles.
* ``find_entity_connections`` — shortest paths and shared neighbours.
"""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations

import networkx as nx

from src.utils.deps import load_spacy

ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "DATE", "MONEY", "EVENT", "PRODUCT", "NORP"}
GRAPH_TYPES = {"PERSON", "ORG", "GPE", "LOC", "EVENT", "PRODUCT"}

_TITLE_WORDS = {"Mr", "Mrs", "Ms", "Dr", "President", "Prime", "Minister", "Chancellor", "Chief",
                "Secretary", "Senator", "Governor", "King", "Queen", "Prince"}
_ORG_HINTS = {"Inc", "Ltd", "Corp", "Corporation", "Bank", "Group", "Party", "Council", "University",
              "Commission", "Association", "Company", "Club", "United", "FC", "BBC", "Agency", "Union"}
_MONTHS = "January February March April May June July August September October November December".split()
# Small gazetteer for lowercase text (the BBC CSV is all lowercase, which
# defeats capitalization cues). Only used by the no-spaCy fallback.
_PLACES = set("""uk usa britain england scotland wales ireland london europe france germany italy spain
china japan india russia iraq iran israel australia canada brazil africa america washington paris
berlin moscow beijing tokyo brussels glasgow edinburgh dublin""".split())
_ORGS = set("""bbc labour conservatives tories eu un nato fifa uefa microsoft google apple sony nintendo yahoo ibm
intel vodafone bt worldcom enron chelsea arsenal liverpool manchester united fa imf""".split())
_HONORIFIC = re.compile(r"\b(?:mr|mrs|ms|dr|sir|lord)\.?\s+([a-z][a-z'-]{2,})")

_STOP_CAPS = {"The", "A", "An", "In", "On", "At", "But", "And", "It", "He", "She", "They", "We", "This",
              "That", "His", "Her", "Their", "Its", "If", "As", "For", "After", "Before", "When", "While"}


class EntityRelationshipMapper:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = load_spacy(spacy_model)
        self.backend = "spacy" if self.nlp is not None else "heuristic"
        self.graph = nx.Graph()

    # -------------------------------------------------------------- entities
    def extract_entities(self, article_text: str, doc=None) -> list[dict]:
        """Entity mentions as dicts with text, label, start, end. Pass ``doc`` to reuse a spaCy parse."""
        if not isinstance(article_text, str) or not article_text.strip():
            return []
        if self.nlp is None:
            return self._heuristic_entities(article_text)
        doc = doc if doc is not None else self.nlp(article_text)
        return [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
                for e in doc.ents if e.label_ in ENTITY_TYPES]

    @staticmethod
    def _heuristic_entities(text: str) -> list[dict]:
        """Fallback: money, dates, and capitalized spans with simple type guesses."""
        found = []
        for m in re.finditer(r"[$£€]\s?\d[\d,.]*\s?(?:bn|m|billion|million|trillion)?", text):
            found.append({"text": m.group().strip(), "label": "MONEY", "start": m.start(), "end": m.end()})
        for m in re.finditer(r"\b(?:%s)(?:\s\d{1,2})?(?:,?\s\d{4})?\b|\b(?:19|20)\d{2}\b" % "|".join(_MONTHS), text):
            found.append({"text": m.group(), "label": "DATE", "start": m.start(), "end": m.end()})
        for m in re.finditer(r"\b[A-Z][a-zA-Z&'.-]+(?:\s+(?:of\s+|de\s+)?[A-Z][a-zA-Z&'.-]+)*", text):
            span = m.group().strip(".")
            words = span.split()
            while words and words[0] in _STOP_CAPS | _TITLE_WORDS:
                words = words[1:]
            if not words or (len(words) == 1 and m.start() == 0) or words[0] in _MONTHS:
                continue
            span = " ".join(words)
            start = m.start() + m.group().find(span)
            before = text[max(0, m.start() - 12):m.start()]
            if any(w in _ORG_HINTS for w in words) or (span.isupper() and len(span) > 1):
                label = "ORG"
            elif any(t in before for t in _TITLE_WORDS) or len(words) == 2:
                label = "PERSON"
            else:
                label = "GPE" if len(words) == 1 else "ORG"
            found.append({"text": span, "label": label, "start": start, "end": start + len(span)})
        if sum(c.isupper() for c in text) < 0.01 * max(len(text), 1):  # essentially lowercase text
            from src.utils.deps import nltk_stopwords
            stops = nltk_stopwords()
            for m in _HONORIFIC.finditer(text):
                if m.group(1) in stops:
                    continue
                found.append({"text": m.group(1), "label": "PERSON", "start": m.start(1), "end": m.end(1)})
            for m in re.finditer(r"\b[a-z]+\b", text):
                w = m.group()
                label = "GPE" if w in _PLACES else "ORG" if w in _ORGS else None
                if label:
                    found.append({"text": w, "label": label, "start": m.start(), "end": m.end()})
        found.sort(key=lambda e: e["start"])
        dedup, last_end = [], -1
        for e in found:
            if e["start"] >= last_end:
                dedup.append(e)
                last_end = e["end"]
        return dedup

    # --------------------------------------------------------- relationships
    def extract_relationships(self, article_text: str, doc=None) -> list[dict]:
        """Candidate (subject, relation, object) triples whose ends overlap entities."""
        if self.nlp is None or not isinstance(article_text, str) or not article_text.strip():
            return self._cooccurrence_relations(article_text)
        doc = doc if doc is not None else self.nlp(article_text)
        ent_of = {}
        for ent in doc.ents:
            if ent.label_ in GRAPH_TYPES:
                for tok in ent:
                    ent_of[tok.i] = ent

        def entity_for(token):
            for t in [token, *token.subtree]:
                if t.i in ent_of:
                    return ent_of[t.i]
            return None

        triples = []
        for verb in (t for t in doc if t.pos_ in {"VERB", "AUX"}):
            subs = [c for c in verb.children if c.dep_ in {"nsubj", "nsubjpass"}]
            objs = [c for c in verb.children if c.dep_ in {"dobj", "attr", "dative"}]
            for prep in (c for c in verb.children if c.dep_ in {"prep", "agent"}):
                objs += [(g, prep.lower_) for g in prep.children if g.dep_ == "pobj"]
            for s in subs:
                se = entity_for(s)
                for o in objs:
                    tok, prep = (o if isinstance(o, tuple) else (o, ""))
                    oe = entity_for(tok)
                    if se is not None and oe is not None and se.text != oe.text:
                        rel = verb.lemma_ + (f" {prep}" if prep else "")
                        triples.append({"source": se.text, "source_type": se.label_, "relation": rel,
                                        "target": oe.text, "target_type": oe.label_,
                                        "negated": any(c.dep_ == "neg" for c in verb.children),
                                        "sentence": verb.sent.text.strip()})
        # Appositives: "Tim Cook, chief executive of Apple" -> (Tim Cook, chief executive of, Apple)
        for tok in doc:
            if tok.dep_ == "appos" and tok.head.i in ent_of:
                head_ent = ent_of[tok.head.i]
                for t in tok.subtree:
                    if t.i in ent_of and ent_of[t.i].text != head_ent.text:
                        role = " ".join(w.text for w in tok.subtree if w.i < ent_of[t.i].start)
                        triples.append({"source": head_ent.text, "source_type": head_ent.label_,
                                        "relation": role.strip().lower() or "associated with",
                                        "target": ent_of[t.i].text, "target_type": ent_of[t.i].label_,
                                        "negated": False, "sentence": tok.sent.text.strip()})
                        break
        return triples

    def _cooccurrence_relations(self, text) -> list[dict]:
        if not isinstance(text, str):
            return []
        ents = [e for e in self._heuristic_entities(text) if e["label"] in GRAPH_TYPES]
        rels = []
        for sent in re.split(r"(?<=[.!?])\s+", text):
            names = [e for e in ents if e["text"] in sent]
            for a, b in combinations({e["text"]: e for e in names}.values(), 2):
                rels.append({"source": a["text"], "source_type": a["label"], "relation": "co-mentioned with",
                             "target": b["text"], "target_type": b["label"], "negated": False, "sentence": sent})
        return rels

    # ------------------------------------------------------- knowledge graph
    def build_knowledge_graph(self, articles, article_ids=None, docs=None) -> nx.Graph:
        """Nodes = entities (with type and mention count); edges = co-occurrence + relations.

        Pass ``docs`` (already parsed spaCy documents) to avoid parsing twice.
        """
        G = nx.Graph()
        articles = list(articles)
        ids = list(article_ids) if article_ids is not None else list(range(len(articles)))
        if docs is None:
            docs = (self.nlp.pipe(articles, batch_size=32) if self.nlp is not None else [None] * len(articles))
        for aid, text, doc in zip(ids, articles, docs):
            ents = {e["text"]: e["label"] for e in self.extract_entities(text, doc) if e["label"] in GRAPH_TYPES}
            for name, label in ents.items():
                if G.has_node(name):
                    G.nodes[name]["mentions"] += 1
                    G.nodes[name]["articles"].add(aid)
                else:
                    G.add_node(name, label=label, mentions=1, articles={aid})
            for a, b in combinations(sorted(ents), 2):
                if G.has_edge(a, b):
                    G[a][b]["weight"] += 1
                else:
                    G.add_edge(a, b, weight=1, relations=Counter())
            for r in self.extract_relationships(text, doc):
                if G.has_edge(r["source"], r["target"]):
                    G[r["source"]][r["target"]]["relations"][r["relation"]] += 1
        self.graph = G
        return G

    def key_players(self, top_n: int = 10, label: str | None = None) -> list[tuple]:
        """Entities ranked by weighted degree centrality."""
        G = self.graph
        nodes = [n for n in G if label is None or G.nodes[n]["label"] == label]
        scores = dict(G.degree(nodes, weight="weight"))
        return sorted(scores.items(), key=lambda x: -x[1])[:top_n]

    def find_entity_connections(self, entity1: str, entity2: str, max_paths: int = 3) -> dict:
        """How two entities are linked in the knowledge graph (direct co-mentions, shared neighbours, paths)."""
        G = self.graph
        def resolve(name):
            """Exact match first, else the most-mentioned node containing the name as a word ("Blair")."""
            exact = next((n for n in G if n.lower() == name.lower()), None)
            if exact is not None:
                return exact
            pattern = re.compile(rf"\b{re.escape(name.lower())}\b")
            partial = [n for n in G if pattern.search(n.lower())]
            return max(partial, key=lambda n: G.nodes[n]["mentions"]) if partial else None

        a, b = resolve(entity1), resolve(entity2)
        if a is None or b is None:
            missing = [e for e, r in ((entity1, a), (entity2, b)) if r is None]
            return {"connected": False, "reason": f"Not in graph: {', '.join(missing)}"}
        result = {"resolved": [a, b], "connected": nx.has_path(G, a, b), "direct": G.has_edge(a, b),
                  "shared_neighbours": sorted(set(G[a]) & set(G[b]))[:10], "paths": []}
        if G.has_edge(a, b):
            result["co_mentions"] = G[a][b]["weight"]
            result["relations"] = dict(G[a][b]["relations"])
        if result["connected"]:
            for i, path in enumerate(nx.shortest_simple_paths(G, a, b)):
                if i >= max_paths:
                    break
                result["paths"].append(path)
        return result
