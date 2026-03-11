"""
run_eval.py  —  Standalone RAG Evaluation Runner
=================================================
Place this in your backend/ folder and run from there.

Usage:
  python run_eval.py                     # run all test cases
  python run_eval.py --id TC001 TC002    # run specific cases
  python run_eval.py --save              # save JSON results
  python run_eval.py --quiet             # no chunk details

Requirements: server must be running on http://127.0.0.1:8000
"""

from __future__ import annotations
import sys, os, json, argparse, asyncio
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

import httpx
from evaluator import (EvalSample, EvalResult, evaluate_sample,
                       print_eval_result, print_batch_summary, PASS_THRESHOLD)

# ── Config — change these ─────────────────────────────────────────────────────
BASE_URL   = "http://127.0.0.1:8000"
USERNAME   = "your_username"    # ← your login username
PASSWORD   = "your_password"    # ← your login password
TEST_FILE  = os.path.join(os.path.dirname(__file__), "test_cases.json")
RESULT_FILE= os.path.join(os.path.dirname(__file__), "eval_results.json")


async def get_token() -> str:
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{BASE_URL}/auth/login",
                         json={"username": USERNAME, "password": PASSWORD})
        if r.status_code != 200:
            print(f"❌ Login failed ({r.status_code}): {r.text}")
            print("   → Edit USERNAME / PASSWORD at the top of run_eval.py")
            sys.exit(1)
        return r.json()["access_token"]


async def get_answer_and_chunks(
    client: httpx.AsyncClient,
    headers: dict,
    question: str,
) -> tuple[str, list[str], list[float], list[str]]:
    """Create a temp session, stream the answer, retrieve chunks, clean up."""
    # 1. Create temp session
    sess = await client.post(f"{BASE_URL}/chat/session", headers=headers,
                             json={"title": f"eval_{datetime.utcnow().isoformat()}"})
    session_id = sess.json()["id"]

    # 2. Stream answer
    full_answer = ""
    async with client.stream("POST", f"{BASE_URL}/chat/{session_id}",
                             headers=headers, json={"question": question}) as resp:
        async for chunk in resp.aiter_text():
            full_answer += chunk

    # 3. Get retrieval info
    hits_res = await client.post(f"{BASE_URL}/evaluate/retrieve", headers=headers,
                                 json={"question": question, "top_k": 5})
    hits      = hits_res.json().get("hits", [])
    chunks    = [h["text"]          for h in hits]
    distances = [h["distance"]      for h in hits]
    sources   = [h["document_name"] for h in hits]

    # 4. Clean up temp session
    await client.delete(f"{BASE_URL}/chat/{session_id}", headers=headers)
    return full_answer.strip(), chunks, distances, sources


async def run_evaluation(ids: list[str] | None, save: bool, verbose: bool):
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║           HR RAG EVALUATION SUITE                           ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    # Load test cases
    if not os.path.exists(TEST_FILE):
        print(f"❌ test_cases.json not found at {TEST_FILE}")
        print("   Create it using the template in the eval/ folder.")
        return
    with open(TEST_FILE) as f:
        data = json.load(f)
    cases = data["test_cases"]
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    if not cases:
        print("❌ No matching test cases found.")
        return

    print(f"📋 {len(cases)} test case(s) to run\n")
    token   = await get_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    eval_results: list[EvalResult] = []

    async with httpx.AsyncClient(timeout=90.0) as client:
        for i, tc in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {tc['id']} — {tc['question'][:55]}…")
            try:
                answer, chunks, distances, sources = await get_answer_and_chunks(
                    client, headers, tc["question"]
                )
                sample = EvalSample(
                    question=tc["question"],
                    expected_answer=tc["expected_answer"],
                    retrieved_chunks=chunks,
                    generated_answer=answer,
                    chunk_distances=distances,
                    chunk_sources=sources,
                )
                result = evaluate_sample(sample)
                eval_results.append(result)
                print_eval_result(result, verbose=verbose)
            except Exception as e:
                print(f"  ⚠️  Error on {tc['id']}: {e}")

    print_batch_summary(eval_results)

    if save and eval_results:
        output = {
            "timestamp":     datetime.utcnow().isoformat(),
            "total":         len(eval_results),
            "passed":        sum(1 for r in eval_results if r.passed),
            "avg_rag_score": round(sum(r.rag_score for r in eval_results) / len(eval_results), 3),
            "pass_threshold":PASS_THRESHOLD,
            "results":       [r.to_dict() for r in eval_results],
        }
        with open(RESULT_FILE, "w") as f:
            json.dump(output, f, indent=2, default=str)
        print(f"💾 Saved → {RESULT_FILE}")
        print(f"   Open eval_dashboard.html in your browser to view visually.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id",     nargs="+", help="Test case IDs (e.g. TC001 TC002)")
    parser.add_argument("--save",   action="store_true", help="Save results to eval_results.json")
    parser.add_argument("--quiet",  action="store_true", help="Skip chunk details in output")
    args = parser.parse_args()
    asyncio.run(run_evaluation(
        ids=args.id, save=args.save, verbose=not args.quiet
    ))
