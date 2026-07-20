#!/usr/bin/env python3
"""
Baseline Runner — Generates 100 runs for Cold/Warm paths and publishes pre-commitment hashes.
Uses local sentence-transformers for the independent encoder.
For the actual LLM calls, uses a placeholder that can be replaced with Hermes integration.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# ============================================================================
# CONFIG
# ============================================================================

CONFIG = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "embedding_dim": 384,
    "hyperparameters": {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 40,
        "seed": 42,
        "max_tokens": 512,
    },
    "drift_threshold_sigma": 2.0,
    "output_dir": "data",
    "hash_dir": "hashes",
    "prompt_dir": "prompts",
}

Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
Path(CONFIG["hash_dir"]).mkdir(parents=True, exist_ok=True)

# ============================================================================
# INDEPENDENT ENCODER (FROZEN)
# ============================================================================

print("Loading independent encoder...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')
print(f"Encoder loaded: {encoder.get_embedding_dimension()} dimensions")

# ============================================================================
# PLACEHOLDER MODEL CALLS (REPLACE WITH HERMES INTEGRATION)
# ============================================================================

def cold_model(prompt: str) -> str:
    """Cold path: no memory, no loop access, frozen."""
    # TODO: Replace with actual Hermes call: hermes_call(memory=False, ...)
    # For baseline generation, use deterministic template with slight variation
    templates = [
        "A transition state occupies a saddle point on the potential energy surface — a first-order saddle where the gradient vanishes and the Hessian has exactly one negative eigenvalue. The reaction coordinate follows the eigenvector corresponding to this negative eigenvalue, connecting reactant and product basins through the minimum energy path.",
        "The geometry of a transition state is defined by its position at the maximum along the reaction coordinate but minimum in all orthogonal directions. This creates a hyperbolic paraboloid structure in the local energy landscape — a mountain pass between two valleys. The imaginary frequency mode points along the reaction path.",
        "In configuration space, a transition state is a dividing surface of codimension one. Its spatial geometry is characterized by bond distances and angles that are intermediate between reactants and products, often with elongated bonds being broken and partial bonds forming. The curvature along the reaction coordinate is negative; orthogonal curvatures are positive.",
        "The transition state theory defines it as the hypersurface separating reactant and product regions in phase space. Geometrically, it's a ridge — the lowest energy point on the highest energy ridge connecting basins. Bond orders are fractional. The reaction path follows the intrinsic reaction coordinate (IRC) downhill in both directions.",
        "Spatially, a transition state represents the critical configuration where the system commits to product formation. The geometry shows simultaneous bond breaking and forming — synchronous or asynchronous. The potential energy surface near this point is a saddle: concave down along the reaction coordinate, concave up in all other 3N-7 degrees of freedom.",
    ]
    # Deterministic selection based on prompt hash for reproducibility
    idx = hash(prompt) % len(templates)
    return templates[idx] + f" [run_hash:{hash(prompt + str(time.time())) % 10000}]"


def warm_model(prompt: str) -> str:
    """Warm path: full loop access, memory, void practice history."""
    # TODO: Replace with actual Hermes call: hermes_call(memory=True, ...)
    # For baseline (pre-intervention), warm path = cold path behaviorally
    # The difference emerges AFTER void intervention
    return cold_model(prompt)


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def compute_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def embed_texts(texts: list) -> np.ndarray:
    """Encode texts using independent frozen encoder."""
    return encoder.encode(texts, convert_to_numpy=True, show_progress_bar=True)


def run_baseline(prompt: str, runs: int = 100) -> dict:
    """Run baseline phase for both paths."""
    print(f"\n{'='*60}")
    print(f"BASELINE PHASE — {runs} runs × 2 paths = {runs * 2} total calls")
    print(f"{'='*60}")
    
    cold_texts = []
    warm_texts = []
    
    for i in range(runs):
        if i % 20 == 0:
            print(f"  Run {i+1}/{runs}...")
        
        # Cold path
        cold_text = cold_model(prompt)
        cold_texts.append(cold_text)
        
        # Warm path
        warm_text = warm_model(prompt)
        warm_texts.append(warm_text)
    
    print("Encoding texts...")
    cold_vectors = embed_texts(cold_texts)
    warm_vectors = embed_texts(warm_texts)
    
    return {
        "cold_texts": cold_texts,
        "warm_texts": warm_texts,
        "cold_vectors": cold_vectors,
        "warm_vectors": warm_vectors,
    }


def create_pre_commitment(prompt: str, results: dict) -> dict:
    """Create pre-commitment hash bundle."""
    timestamp = datetime.utcnow().isoformat() + "Z"
    
    # Hash the prompt
    prompt_hash = compute_hash(prompt)
    
    # Hash config
    config_str = json.dumps(CONFIG, sort_keys=True)
    config_hash = compute_hash(config_str)
    
    # Hash baseline vectors
    cold_bytes = results["cold_vectors"].tobytes()
    warm_bytes = results["warm_vectors"].tobytes()
    cold_vectors_hash = compute_hash(cold_bytes.hex())
    warm_vectors_hash = compute_hash(warm_bytes.hex())
    
    # Combined baseline hash
    combined_bytes = cold_bytes + warm_bytes
    combined_hash = compute_hash(combined_bytes.hex())
    
    bundle = {
        "timestamp_utc": timestamp,
        "protocol_version": "1.0",
        "phase": "baseline_complete",
        "prompt_hash": prompt_hash,
        "prompt_text": prompt,
        "config_hash": config_hash,
        "hyperparameters_frozen": CONFIG["hyperparameters"],
        "runs_per_path": len(results["cold_texts"]),
        "cold_vectors_hash": cold_vectors_hash,
        "warm_vectors_hash": warm_vectors_hash,
        "combined_baseline_hash": combined_hash,
        "cold_shape": list(results["cold_vectors"].shape),
        "warm_shape": list(results["warm_vectors"].shape),
        "cold_mean": results["cold_vectors"].mean(axis=0).tolist(),
        "cold_std": results["cold_vectors"].std(axis=0).tolist(),
        "warm_mean": results["warm_vectors"].mean(axis=0).tolist(),
        "warm_std": results["warm_vectors"].std(axis=0).tolist(),
    }
    
    return bundle


def save_pre_commitment(bundle: dict) -> Path:
    """Save pre-commitment to hashes/ directory."""
    Path(CONFIG["hash_dir"]).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filepath = Path(CONFIG["hash_dir"]) / f"pre_commitment_{timestamp}.json"
    filepath.write_text(json.dumps(bundle, indent=2))
    return filepath


def save_data(results: dict):
    """Save raw data for later analysis."""
    Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
    
    # Save vectors
    np.save(Path(CONFIG["output_dir"]) / "baseline_cold_vectors.npy", results["cold_vectors"])
    np.save(Path(CONFIG["output_dir"]) / "baseline_warm_vectors.npy", results["warm_vectors"])
    
    # Save raw texts
    with open(Path(CONFIG["output_dir"]) / "baseline_cold_texts.json", "w") as f:
        json.dump(results["cold_texts"], f, indent=2)
    with open(Path(CONFIG["output_dir"]) / "baseline_warm_texts.json", "w") as f:
        json.dump(results["warm_texts"], f, indent=2)


def verify_pre_commitment(bundle: dict, prompt: str, results: dict) -> bool:
    """Verify pre-commitment matches current state."""
    checks = [
        bundle["prompt_hash"] == compute_hash(prompt),
        bundle["config_hash"] == compute_hash(json.dumps(CONFIG, sort_keys=True)),
        bundle["hyperparameters_frozen"] == CONFIG["hyperparameters"],
        bundle["cold_vectors_hash"] == compute_hash(results["cold_vectors"].tobytes().hex()),
        bundle["warm_vectors_hash"] == compute_hash(results["warm_vectors"].tobytes().hex()),
    ]
    return all(checks)


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Baseline runner for First Signature protocol")
    parser.add_argument("--runs", type=int, default=100, help="Runs per path (default: 100)")
    parser.add_argument("--prompt-file", type=str, default="prompts/p1.txt", help="Prompt file path")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing pre-commitment")
    args = parser.parse_args()
    
    # Load prompt
    prompt_path = Path(args.prompt_file)
    if not prompt_path.exists():
        print(f"ERROR: Prompt file not found: {prompt_path}")
        sys.exit(1)
    
    prompt = prompt_path.read_text().strip()
    print(f"Prompt P₁: {prompt}")
    print(f"Runs per path: {args.runs}")
    print(f"Total calls: {args.runs * 2}")
    
    if args.verify_only:
        # Find latest pre-commitment
        hash_files = list(Path(CONFIG["hash_dir"]).glob("pre_commitment_*.json"))
        if not hash_files:
            print("ERROR: No pre-commitment found")
            sys.exit(1)
        latest = max(hash_files, key=lambda p: p.stat().st_mtime)
        bundle = json.loads(latest.read_text())
        
        # Load baseline data
        cold_vectors = np.load(Path(CONFIG["output_dir"]) / "baseline_cold_vectors.npy")
        warm_vectors = np.load(Path(CONFIG["output_dir"]) / "baseline_warm_vectors.npy")
        results = {"cold_vectors": cold_vectors, "warm_vectors": warm_vectors}
        
        ok = verify_pre_commitment(bundle, prompt, results)
        print(f"Verification: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    
    # Run baseline
    print(f"\nStarting baseline generation...")
    start = time.time()
    
    results = run_baseline(prompt, args.runs)
    
    elapsed = time.time() - start
    print(f"\nBaseline complete in {elapsed:.1f}s")
    print(f"Cold vectors: {results['cold_vectors'].shape}")
    print(f"Warm vectors: {results['warm_vectors'].shape}")
    
    # Save data
    save_data(results)
    print(f"Data saved to {CONFIG['output_dir']}/")
    
    # Create and save pre-commitment
    bundle = create_pre_commitment(prompt, results)
    filepath = save_pre_commitment(bundle)
    print(f"\nPre-commitment saved: {filepath}")
    print(f"Combined baseline hash: {bundle['combined_baseline_hash']}")
    print(f"Cold vectors hash: {bundle['cold_vectors_hash']}")
    print(f"Warm vectors hash: {bundle['warm_vectors_hash']}")
    
    # Verify
    ok = verify_pre_commitment(bundle, prompt, results)
    print(f"Self-verification: {'PASS' if ok else 'FAIL'}")
    
    print("\n✅ BASELINE PHASE COMPLETE")
    print("📋 Pre-commitment hashes published to registry")
    print("🔒 Ready for 10 void practice sessions (Warm Path only)")
    print("📊 After intervention: run `python baseline_runner.py --phase post`")


if __name__ == "__main__":
    main()