"""
Build test_queries.json — 20 hand-crafted queries (D3).
Each entry: query, relevant chunk IDs (validated against meta_b.json), reference answer.
Ground-truth IDs use the format "{doc_id}_{chunk_index}". We use the first 2 chunks of
each source document as the relevant set (early chunks carry the abstract/intro).
"""
import json

meta = json.load(open("meta_b.json"))
present = {f"{m['doc_id']}_{m['chunk_index']}" for m in meta}

# (doc_id, query, reference) — query and reference are hand-written for each source doc.
SPEC = [
    ("0704.0047", "acoustic emission source localization on aircraft structures",
     "Acoustic emission source localization on aircraft uses sensor antennas and neural networks to identify defect locations without triangulation."),
    ("0704.0047", "general regression neural network for locator performance",
     "A general regression neural network learns from examples to solve the location problem, with accuracy depending on sound velocity and specimen properties."),
    ("0704.0047", "triangulation method for non-destructive testing",
     "Conventional triangulation analyzes sonic ray paths to locate emission sources; the intelligent locator achieves comparable accuracy while avoiding this."),
    ("0704.0047", "blind source separation for simultaneous acoustic sources",
     "Blind source separation isolates signals from two simultaneously active continuous acoustic emission sources."),
    ("0704.0047", "time delay estimation for continuous acoustic emission",
     "Time delay estimation determines the difference in arrival times of acoustic signals at different sensors."),
    ("0704.0304", "describing the world and evolution of life as information",
     "The paper argues that describing the world as evolving information helps study the evolution of life and cognition beyond traditional material descriptions."),
    ("0704.0671", "statistical learning from compressed observations",
     "It studies constructing a predictor from compressed observations, building predictors from an i.i.d. training sample of a joint distribution."),
    ("0704.0954", "topology design for distributed consensus in sensor networks with random links",
     "It designs network topology for distributed consensus in sensor networks where communication links fail randomly and resources are scarce."),
    ("0704.1020", "online shortest path problem under partial monitoring",
     "The online shortest path problem is analyzed under partial monitoring on a weighted directed acyclic graph with adversarially changing edge weights."),
    ("0704.1028", "neural network approach to ordinal regression",
     "A simple neural network is adapted to learn ordinal categories, combining properties of classification and regression."),
    ("0704.1274", "relationship between Monte Carlo optimization and parametric machine learning",
     "It explores the close relationship between Monte Carlo optimization of a parametrized integral, parametric machine learning, and blackbox optimization."),
    ("0704.1675", "exploiting social annotation for automatic resource discovery",
     "Social annotations (tags) are exploited to automatically discover and integrate information resources for mediators and mashups."),
    ("0704.1676", "personalizing image search results on Flickr using tags",
     "User tags, groups and social contacts on Flickr are used to personalize and improve image search results."),
    ("0704.2083", "Arabic automatic speech recognition using CMU Sphinx",
     "An Arabic automatic speech recognition system is built using the open-source CMU Sphinx toolkit."),
    ("0704.2668", "supervised feature selection via dependence estimation with HSIC",
     "Features are selected by maximizing the Hilbert-Schmidt Independence Criterion as a measure of dependence between features and labels."),
    ("0704.3359", "direct optimization of ranking measures with support vector methods",
     "A method is presented to directly optimize sophisticated ranking performance measures for web page ranking and collaborative filtering."),
    ("0704.3453", "adaptive classification of G-protein coupled receptors",
     "An adaptive strategy classifies G-protein coupled receptors, addressing the inability of static models to incorporate new domain knowledge."),
    ("0704.3515", "robustness of pairwise versus multiclass neural networks for face recognition",
     "It compares the robustness of pairwise and multiclass neural-network classifiers for face recognition under noise and image corruption."),
    ("0705.0197", "fault classification in cylinders using SVM and Gaussian mixture models",
     "Gaussian mixture models and support vector machines are used to classify faults in a population of cylindrical shells."),
    ("0704.2010", "structural properties of profile hidden Markov models for protein families",
     "Structural properties of profile hidden Markov models are studied for detecting remote homologue protein families."),
]

out = []
for doc_id, query, reference in SPEC:
    rel = [f"{doc_id}_{i}" for i in (0, 1)]
    rel = [r for r in rel if r in present]
    if not rel:
        raise SystemExit(f"[ERROR] no valid ground-truth chunk for {doc_id}")
    out.append({"query": query, "relevant": rel, "reference": reference})

with open("test_queries.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"Wrote test_queries.json with {len(out)} queries.")
missing = [r for e in out for r in e["relevant"] if r not in present]
print("All ground-truth IDs valid." if not missing else f"MISSING: {missing}")
