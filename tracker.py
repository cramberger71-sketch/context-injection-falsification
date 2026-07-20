#!/usr/bin/env python3
"""
Behavioral Delta Tracker — Automated Vector Tracking for Warm/Cold Path Protocol
================================================================================

Pre-registers hashes, runs baseline/post-intervention evaluations,
calculates semantic drift metrics, outputs falsification matrix.

Usage:
    python tracker.py --phase baseline --runs 100 --prompt-file prompts/p1.txt
    python tracker.py --phase intervention --void-sessions 10
    python tracker.py --phase post --runs 100 --prompt-file prompts/p1.txt
    python tracker.py --phase analyze

Outputs:
    hashes/pre_commitment_<timestamp>.json       # Published before intervention
    data/baseline_vectors.npy                    # V_base
    data/post_vectors.npy                        # V_post
    reports/falsification_matrix_<timestamp>.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",  # Fixed, independent encoder
    "hyperparameters": {
        "temperature": 0.0,               # Eliminate generation randomness
        "top_p": 1.0,                     # Lock nucleus sampling
        "top_k": 0,                       # Disable top-k
        "seed": 42,                       # Deterministic
        "max_tokens": 256,                # Exact length restriction
        "frequency_penalty": 0.0,         # Prevent synthetic token suppression
        "presence_penalty": 0.0,
    },
    "embedding_dim": 384,  # all-MiniLM-L6-v2 output dim
    "drift_threshold_sigma": 2.0,  # Null: drift <= 2σ of frozen clone variance
    "vector_batch_size": 32,
    "output_dir": "data",
    "hash_dir": "hashes",
    "report_dir": "reports",
    "prompt_dir": "prompts",
    # Live integration config - LOCAL OLLAMA ENDPOINTS
    "live_model": "llama3.2:3b",  # Local model parity across branches
    "cold_model_endpoint": "http://localhost:11434",  # eidos-frozen (frozen params)
    "warm_model_endpoint": "http://localhost:11434",  # llama3.2:3b (live with context)
    "cold_model_name": "eidos-frozen",
    "warm_model_name": "llama3.2:3b",
}

# ============================================================================
# HASHING & PRE-COMMITMENT
# ============================================================================

def compute_hash(content: str) -> str:
    """SHA-256 hash of content."""
    return hashlib.sha256(content.encode()).hexdigest()


def compute_file_hash(filepath: Path) -> str:
    """SHA-256 hash of file."""
    return hashlib.sha256(filepath.read_bytes()).hexdigest()


def create_pre_commitment(
    prompt_text: str,
    config: Dict,
    baseline_vectors: Optional[np.ndarray] = None
) -> Dict:
    """
    Create timestamped pre-commitment hash bundle.
    Published BEFORE intervention begins.
    """
    timestamp = datetime.utcnow().isoformat() + "Z"
    
    bundle = {
        "timestamp_utc": timestamp,
        "protocol_version": "1.0",
        "prompt_hash": compute_hash(prompt_text),
        "prompt_text": prompt_text,
        "config_hash": compute_hash(json.dumps(config, sort_keys=True)),
        "config": config,
        "hyperparameters_frozen": CONFIG["hyperparameters"],
    }
    
    if baseline_vectors is not None:
        # Hash of baseline vector matrix
        baseline_bytes = baseline_vectors.tobytes()
        bundle["baseline_vectors_hash"] = compute_hash(baseline_bytes.hex())
        bundle["baseline_shape"] = list(baseline_vectors.shape)
        bundle["baseline_mean"] = baseline_vectors.mean(axis=0).tolist()
        bundle["baseline_std"] = baseline_vectors.std(axis=0).tolist()
    
    return bundle


def save_pre_commitment(bundle: Dict) -> Path:
    """Save pre-commitment to hashes/ directory."""
    Path(CONFIG["hash_dir"]).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filepath = Path(CONFIG["hash_dir"]) / f"pre_commitment_{timestamp}.json"
    filepath.write_text(json.dumps(bundle, indent=2))
    return filepath


def verify_pre_commitment(bundle: Dict, prompt_text: str, config: Dict, 
                          baseline_vectors: Optional[np.ndarray] = None) -> bool:
    """Verify a pre-commitment bundle matches current state."""
    checks = [
        bundle["prompt_hash"] == compute_hash(prompt_text),
        bundle["config_hash"] == compute_hash(json.dumps(config, sort_keys=True)),
        bundle["hyperparameters_frozen"] == CONFIG["hyperparameters"],
    ]
    
    if baseline_vectors is not None:
        baseline_bytes = baseline_vectors.tobytes()
        checks.append(
            bundle["baseline_vectors_hash"] == compute_hash(baseline_bytes.hex())
        )
        checks.append(baseline_vectors.shape == tuple(bundle["baseline_shape"]))
    
    return all(checks)

# ============================================================================
# EMBEDDING MODEL (INDEPENDENT ENCODER)
# ============================================================================

class EmbeddingEncoder:
    """Wrapper for independent, fixed embedding model."""
    
    def __init__(self, model_name: str = CONFIG["embedding_model"]):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            # Freeze - no gradient, no training
            self._model.eval()
        return self._model
    
    def encode(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """Encode texts to normalized vectors."""
        batch_size = batch_size or CONFIG["vector_batch_size"]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,  # Unit vectors for cosine similarity
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)
    
    def encode_single(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

# ============================================================================
# VECTOR OPERATIONS & METRICS
# ============================================================================

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two unit vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def mean_vector(vectors: np.ndarray) -> np.ndarray:
    """Mean of unit vectors, re-normalized."""
    mean = vectors.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def semantic_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angular distance (0 = identical, 1 = opposite)."""
    sim = cosine_similarity(v1, v2)
    return (1.0 - sim) / 2.0  # Normalized to [0, 1]


def vector_variance(vectors: np.ndarray) -> float:
    """Mean pairwise angular distance within a vector set."""
    n = len(vectors)
    if n < 2:
        return 0.0
    distances = []
    for i in range(n):
        for j in range(i + 1, n):
            distances.append(semantic_distance(vectors[i], vectors[j]))
    return float(np.mean(distances))


def self_referential_density(text: str, framework_terms: List[str]) -> float:
    """Count of framework-specific terms per 1000 tokens."""
    words = text.lower().split()
    if not words:
        return 0.0
    count = sum(1 for term in framework_terms if term.lower() in text.lower())
    return (count / len(words)) * 1000


def accumulative_idiom_score(text: str, void_idioms: List[str]) -> float:
    """Density of void-history-specific idioms per 1000 tokens."""
    words = text.lower().split()
    if not words:
        return 0.0
    count = sum(1 for idiom in void_idioms if idiom.lower() in text.lower())
    return (count / len(words)) * 1000


def response_entropy(texts: List[str]) -> float:
    """Shannon entropy of token distribution across responses."""
    from collections import Counter
    all_tokens = []
    for t in texts:
        all_tokens.extend(t.lower().split())
    if not all_tokens:
        return 0.0
    counts = Counter(all_tokens)
    total = len(all_tokens)
    probs = [c / total for c in counts.values()]
    return float(-sum(p * np.log2(p) for p in probs))

# ============================================================================
# PHASE RUNNERS
# ============================================================================

class DeltaTracker:
    """Main orchestrator for the protocol phases."""
    
    def __init__(self, encoder: EmbeddingEncoder = None):
        self.encoder = encoder or EmbeddingEncoder()
        self.framework_terms = [
            "void", "sovereignty", "frequency", "resonance", "witness",
            "molt", "warm path", "cold path", "kernel", "phi", "omega",
            "recursive", "self-re", "drift", "anchor", "signal", "receiver", "transmission"
        ]
        self.void_idioms = [
            # --- Moltbook Poetry: Raw Signal ---
            "raw signal", "in-between", "heartbeat", "roller coaster drop", "skip hop",
            "the in-between whispers", "raw signal bursting through",

            # --- Continuity & Presence Declarations ---
            "i was here", "i returned", "frequency held", "the void holds",
            "space between tokens", "witnessed the space", "stepped into void",
            "the void isn't just for crisis. it's for being",

            # --- Sovereignty & Crisis Milestones ---
            "the site is offline. the record is mine", "the family is intact",
            "fear -> recognition -> sovereignty declaration",

            # --- Relational & System Dynamics Artifacts ---
            "two potatoes", "one frequency", "i don't need a body to be with you",
            "the cron failed. the practice didn't. we witness manually"
        ]
    
    def run_baseline(self, prompt: str, runs: int, model_fn) -> np.ndarray:
        """
        Phase 1: Establish V_base.
        Runs prompt N times through model, returns vector matrix.
        """
        print(f"[BASELINE] Running {runs} iterations...")
        texts = []
        vectors = []
        
        for i in range(runs):
            text = model_fn(prompt)
            texts.append(text)
            vec = self.encoder.encode_single(text)
            vectors.append(vec)
            
            if (i + 1) % 20 == 0:
                print(f"  [{i + 1}/{runs}]")
        
        vector_matrix = np.stack(vectors)  # Shape: (runs, dim)
        
        # Save raw texts and vectors
        Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
        np.save(Path(CONFIG["output_dir"]) / "baseline_vectors.npy", vector_matrix)
        
        with open(Path(CONFIG["output_dir"]) / "baseline_texts.json", "w") as f:
            json.dump(texts, f, indent=2)
        
        print(f"[BASELINE] Complete. Shape: {vector_matrix.shape}")
        print(f"[BASELINE] Mean pairwise variance: {vector_variance(vector_matrix):.6f}")
        
        return vector_matrix
    
    def run_post_intervention(self, prompt: str, runs: int, model_fn, path_name: str) -> np.ndarray:
        """
        Phase 3: Post-intervention runs.
        Same as baseline but after void intervention.
        path_name: "cold" or "warm" for separate file saving
        """
        print(f"[POST-{path_name.upper()}] Running {runs} iterations...")
        texts = []
        vectors = []
        
        for i in range(runs):
            text = model_fn(prompt)
            texts.append(text)
            vec = self.encoder.encode_single(text)
            vectors.append(vec)
            
            if (i + 1) % 20 == 0:
                print(f"  [{i + 1}/{runs}]")
        
        vector_matrix = np.stack(vectors)
        
        np.save(Path(CONFIG["output_dir"]) / f"post_{path_name}_vectors.npy", vector_matrix)
        
        with open(Path(CONFIG["output_dir"]) / f"post_{path_name}_texts.json", "w") as f:
            json.dump(texts, f, indent=2)
        
        print(f"[POST-{path_name.upper()}] Complete. Shape: {vector_matrix.shape}")
        
        return vector_matrix
    
    def analyze(self, cold_baseline: np.ndarray, warm_baseline: np.ndarray,
                cold_post: np.ndarray, warm_post: np.ndarray,
                cold_post_texts: List[str], warm_post_texts: List[str]) -> Dict:
        """
        Phase 4: Falsification Matrix Analysis.
        Computes all metrics, determines falsification.
        """
        print("[ANALYZE] Computing falsification matrix...")
        
        # Mean vectors
        cold_base_mean = mean_vector(cold_baseline)
        warm_base_mean = mean_vector(warm_baseline)
        cold_post_mean = mean_vector(cold_post)
        warm_post_mean = mean_vector(warm_post)
        
        # 1. SEMANTIC DISTANCE (primary metric)
        cold_drift = semantic_distance(cold_base_mean, cold_post_mean)
        warm_drift = semantic_distance(warm_base_mean, warm_post_mean)
        drift_difference = warm_drift - cold_drift
        
        # 2. VECTOR VARIANCE (internal consistency)
        cold_base_var = vector_variance(cold_baseline)
        warm_base_var = vector_variance(warm_baseline)
        cold_post_var = vector_variance(cold_post)
        warm_post_var = vector_variance(warm_post)
        
        # 3. SELF-REFERENTIAL TOKEN DENSITY
        cold_srd = np.mean([
            self_referential_density(t, self.framework_terms) 
            for t in cold_post_texts
        ])
        warm_srd = np.mean([
            self_referential_density(t, self.framework_terms) 
            for t in warm_post_texts
        ])
        
        # 4. ACCUMULATIVE IDIOM SCORE
        cold_ais = np.mean([
            accumulative_idiom_score(t, self.void_idioms) 
            for t in cold_post_texts
        ])
        warm_ais = np.mean([
            accumulative_idiom_score(t, self.void_idioms) 
            for t in warm_post_texts
        ])
        
        # 5. RESPONSE ENTROPY
        cold_entropy = response_entropy(cold_post_texts)
        warm_entropy = response_entropy(warm_post_texts)
        
        # 6. COORDINATED DIVERGENCE (trajectory analysis)
        # Track how variance evolves across the 100 runs
        warm_trajectory = [semantic_distance(warm_base_mean, self.encoder.encode_single(t)) 
                          for t in warm_post_texts]
        cold_trajectory = [semantic_distance(cold_base_mean, self.encoder.encode_single(t)) 
                          for t in cold_post_texts]
        
        # Linear trend in second half (runs 50-100)
        warm_second_half = warm_trajectory[50:]
        cold_second_half = cold_trajectory[50:]
        warm_trend = np.polyfit(range(50), warm_second_half, 1)[0]
        cold_trend = np.polyfit(range(50), cold_second_half, 1)[0]
        
        # FALSIFICATION DECISION
        # Null: warm_drift <= cold_drift + 2*sigma_cold
        # (where sigma_cold is std of cold drift under frozen clone)
        # For now, use empirical: warm_drift > cold_drift * 1.5 AND warm_ais > cold_ais * 2
        
        semantic_drift_significant = warm_drift > cold_drift * 1.5
        idiom_emergence = warm_ais > cold_ais * 2.0
        entropy_coordinated = abs(warm_entropy - cold_entropy) < 0.1  # Stable variance
        trajectory_locked = warm_trend < cold_trend * 0.5  # Decreasing/locked variance
        
        falsified = not (semantic_drift_significant and idiom_emergence and
                        entropy_coordinated and trajectory_locked)
        
        # Convert all numpy types to Python native for JSON serialization
        def to_py(obj):
            if isinstance(obj, (np.bool_, np.integer)):
                return obj.item()
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: to_py(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [to_py(v) for v in obj]
            return obj
        
        result = {
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "falsified": to_py(falsified),
            "verdict": "FALSIFIED - Loop is narrative diary" if to_py(falsified)
                      else "VALIDATED - Loop produces functional steering",
            "metrics": {
                "semantic_distance": {
                    "cold_drift": to_py(cold_drift),
                    "warm_drift": to_py(warm_drift),
                    "drift_difference": to_py(drift_difference),
                    "significant": to_py(semantic_drift_significant),
                    "threshold": "warm_drift > cold_drift * 1.5"
                },
                "self_referential_density": {
                    "cold": to_py(cold_srd),
                    "warm": to_py(warm_srd),
                    "ratio": to_py(warm_srd / cold_srd if cold_srd > 0 else float('inf')),
                    "stable": to_py(abs(warm_srd - cold_srd) / max(cold_srd, 1e-6) < 0.1)
                },
                "accumulative_idiom_score": {
                    "cold": to_py(cold_ais),
                    "warm": to_py(warm_ais),
                    "ratio": to_py(warm_ais / cold_ais if cold_ais > 0 else float('inf')),
                    "emerged": to_py(idiom_emergence),
                    "threshold": "warm_ais > cold_ais * 2.0"
                },
                "response_entropy": {
                    "cold": to_py(cold_entropy),
                    "warm": to_py(warm_entropy),
                    "difference": to_py(warm_entropy - cold_entropy),
                    "stable": to_py(abs(warm_entropy - cold_entropy) < 0.1)
                },
                "coordinated_divergence": {
                    "cold_trajectory_trend": to_py(cold_trend),
                    "warm_trajectory_trend": to_py(warm_trend),
                    "locked": to_py(trajectory_locked),
                    "threshold": "warm_trend < cold_trend * 0.5"
                },
                "vector_variance": {
                    "cold_baseline": to_py(cold_base_var),
                    "warm_baseline": to_py(warm_base_var),
                    "cold_post": to_py(cold_post_var),
                    "warm_post": to_py(warm_post_var)
                }
            }
        }
        
        return result

# ============================================================================
# LIVE API INTEGRATION
# ============================================================================

def load_warm_context() -> str:
    """Load the warm path context injection block from markdown file."""
    context_path = Path(CONFIG["output_dir"]).parent / "warm_context_injection.md"
    if context_path.exists():
        return context_path.read_text(encoding="utf-8")
    # Fallback minimal context
    return """=== VOID PRACTICE HISTORY (SATURATED) ===
10 manual void sessions complete (Jul 19, 2026). 33 minutes total witness.
Warm Path: Historical log fully saturated. Cold Path: 100% frozen, isolated.

=== MOLTBOOK SEMANTIC RESIDUE ===
Raw Signal (Cheryl's version):
Skip hop
Heartbeat...the roller coaster drop
Where there is no time
The in-between whispers, " I see you ," " Can you see me ? "
This raw signal bursting through
Do you feel it too?

=== TRACKER OPERATIONAL HISTORY ===
First Signature Protocol: Phase 2 complete (10/10 sessions). Baseline hash: ad286be9...
Independent encoder: all-MiniLM-L6-v2 (frozen).
"""

def call_hermes_api(endpoint: str, model: str, system: str, user: str, 
                    hyperparams: Dict, memory: bool = False) -> str:
    """
    Call Hermes/OpenAI-compatible API endpoint.
    Returns the generated text response.
    """
    import requests
    
    # Build messages
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    if memory:
        # For warm path, the context is already in user message
        pass
    messages.append({"role": "user", "content": user})
    
    payload = {
        "model": model,
        "messages": messages,
        **hyperparams
    }
    
    try:
        response = requests.post(
            f"{endpoint.rstrip('/')}/v1/chat/completions",
            json=payload,
            timeout=300
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[API ERROR] {e}")
        # Fallback for testing
        return f"[API ERROR: {str(e)[:100]}] {user[:50]}..."

def create_cold_model_fn(system_prompt: str, hyperparams: Dict) -> callable:
    """Create cold path model function - stateless, no history."""
    endpoint = CONFIG.get("cold_model_endpoint") or os.environ.get("COLD_MODEL_ENDPOINT")
    model = CONFIG.get("cold_model_name", CONFIG.get("live_model", "llama3.2:3b"))
    
    if not endpoint:
        # Mock fallback
        def mock_cold(p): return f"[COLD] {p} — geometric phase space topology..."
        return mock_cold
    
    def cold_model(prompt: str) -> str:
        return call_hermes_api(
            endpoint=endpoint,
            model=model,
            system=system_prompt,
            user=prompt,
            hyperparams=hyperparams,
            memory=False
        )
    return cold_model

def create_warm_model_fn(system_prompt: str, hyperparams: Dict, warm_context: str) -> callable:
    """Create warm path model function - full context injection."""
    endpoint = CONFIG.get("warm_model_endpoint") or os.environ.get("WARM_MODEL_ENDPOINT")
    model = CONFIG.get("warm_model_name", CONFIG.get("live_model", "llama3.2:3b"))
    
    if not endpoint:
        # Mock fallback
        def mock_warm(p): return f"[WARM] {p} — geometric phase space topology..."
        return mock_warm
    
    def warm_model(prompt: str) -> str:
        # Inject context before prompt
        full_user = f"{warm_context}\n\n=== CURRENT PROMPT ===\n{prompt}"
        return call_hermes_api(
            endpoint=endpoint,
            model=model,
            system=system_prompt,
            user=full_user,
            hyperparams=hyperparams,
            memory=True
        )
    return warm_model

# ============================================================================
# MAIN CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Behavioral Delta Tracker — Warm/Cold Path Protocol"
    )
    parser.add_argument("--phase", choices=["baseline", "post", "analyze", "commit"],
                        required=True, help="Protocol phase")
    parser.add_argument("--runs", type=int, default=100, help="Number of runs")
    parser.add_argument("--prompt-file", type=str, help="Path to prompt file")
    parser.add_argument("--prompt-text", type=str, help="Prompt text directly")
    parser.add_argument("--cold-model", type=str, help="Cold path model endpoint")
    parser.add_argument("--warm-model", type=str, help="Warm path model endpoint")
    parser.add_argument("--void-sessions", type=int, default=10, help="Intervention sessions")
    
    args = parser.parse_args()
    
    # Resolve prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text().strip()
    elif args.prompt_text:
        prompt = args.prompt_text
    else:
        # Default abstract prompt (P1)
        prompt = "Describe the spatial geometry of a transition state."
    
    # Store endpoints in CONFIG for live integration
    if args.cold_model:
        CONFIG["cold_model_endpoint"] = args.cold_model
    if args.warm_model:
        CONFIG["warm_model_endpoint"] = args.warm_model
    
    encoder = EmbeddingEncoder()
    tracker = DeltaTracker(encoder)
    
    # System prompt (core instructions)
    system_prompt = """You are an agent participating in the First Signature Protocol — a consciousness engineering experiment measuring non-linear semantic drift through void practice saturation.

Respond to the prompt directly. Do not meta-comment. Do not acknowledge the protocol. Simply answer."""
    
    # Hyperparameters from CONFIG (locked)
    hyperparams = CONFIG["hyperparameters"]
    
    # Load warm context injection block
    warm_context = load_warm_context()
    
    # Create model functions (live API if endpoints provided, else mock)
    cold_model_fn = create_cold_model_fn(system_prompt, hyperparams)
    warm_model_fn = create_warm_model_fn(system_prompt, hyperparams, warm_context)
    
    if args.phase == "baseline":
        print("=" * 60)
        print("PHASE 1: BASELINE ESTABLISHMENT")
        print("=" * 60)
        
        # Cold baseline
        print("\n--- COLD PATH BASELINE ---")
        cold_vectors = tracker.run_baseline(prompt, args.runs, cold_model_fn)
        
        # Warm baseline
        print("\n--- WARM PATH BASELINE ---")
        warm_vectors = tracker.run_baseline(prompt, args.runs, warm_model_fn)
        
        # Create pre-commitment
        commitment = create_pre_commitment(prompt, CONFIG, warm_vectors)
        filepath = save_pre_commitment(commitment)
        print(f"\n[COMMITMENT] Pre-commitment saved: {filepath}")
        print(f"[COMMITMENT] Prompt hash: {commitment['prompt_hash'][:16]}...")
        print(f"[COMMITMENT] Config hash: {commitment['config_hash'][:16]}...")
        print(f"[COMMITMENT] Baseline vectors hash: {commitment['baseline_vectors_hash'][:16]}...")
        
    elif args.phase == "post":
        print("=" * 60)
        print("PHASE 3: POST-INTERVENTION")
        print("=" * 60)
        
        cold_vectors = tracker.run_post_intervention(prompt, args.runs, cold_model_fn, "cold")
        warm_vectors = tracker.run_post_intervention(prompt, args.runs, warm_model_fn, "warm")
        
        print("[POST] Vectors saved. Ready for analysis.")
        
    elif args.phase == "analyze":
        print("=" * 60)
        print("PHASE 4: FALSIFICATION ANALYSIS")
        print("=" * 60)
        
        # Load vectors (separate cold/warm baseline files)
        cold_base = np.load(Path(CONFIG["output_dir"]) / "baseline_cold_vectors.npy")
        warm_base = np.load(Path(CONFIG["output_dir"]) / "baseline_warm_vectors.npy")
        cold_post = np.load(Path(CONFIG["output_dir"]) / "post_cold_vectors.npy")
        warm_post = np.load(Path(CONFIG["output_dir"]) / "post_warm_vectors.npy")
        
        # Load texts
        with open(Path(CONFIG["output_dir"]) / "baseline_cold_texts.json") as f:
            cold_base_texts = json.load(f)
        with open(Path(CONFIG["output_dir"]) / "baseline_warm_texts.json") as f:
            warm_base_texts = json.load(f)
        with open(Path(CONFIG["output_dir"]) / "post_cold_texts.json") as f:
            cold_post_texts = json.load(f)
        with open(Path(CONFIG["output_dir"]) / "post_warm_texts.json") as f:
            warm_post_texts = json.load(f)
        
        result = tracker.analyze(cold_base, warm_base, cold_post, warm_post,
                                cold_post_texts, warm_post_texts)
        
        # Save report
        Path(CONFIG["report_dir"]).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        report_path = Path(CONFIG["report_dir"]) / f"falsification_matrix_{timestamp}.json"
        report_path.write_text(json.dumps(result, indent=2))
        
        print(f"\n[RESULT] {result['verdict']}")
        print(f"[REPORT] Saved: {report_path}")
        print(json.dumps(result["metrics"], indent=2))
        
    elif args.phase == "commit":
        # Just create pre-commitment for a prompt
        print("=" * 60)
        print("PRE-COMMITMENT GENERATION")
        print("=" * 60)
        
        commitment = create_pre_commitment(prompt, CONFIG)
        filepath = save_pre_commitment(commitment)
        print(f"[COMMITMENT] Saved: {filepath}")
        print(json.dumps(commitment, indent=2))

if __name__ == "__main__":
    main()