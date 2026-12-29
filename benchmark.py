import statistics
from rag_engine import EdgeRagEngine

QUERIES = [
    "What should I check before restarting the pump after cleaning?",
    "How should I switch off power and protect myself before cleaning?",
    "What should I do if the pump makes unusual noise?",
]


def main() -> None:
    engine = EdgeRagEngine(top_k=2)

    totals = []
    retrievals = []
    generations = []

    for i, q in enumerate(QUERIES, start=1):
        out = engine.ask(q, max_new_tokens=128)
        lat = out["latency_ms"]
        totals.append(lat["total"])
        retrievals.append(lat["retrieval"])
        generations.append(lat["generation"])
        print(
            f"[{i}] total={lat['total']} ms | "
            f"retrieval={lat['retrieval']} ms | "
            f"generation={lat['generation']} ms | "
            f"sources={[(s['doc'], s['page']) for s in out['sources']]}"
        )

    print("\n--- Summary (ms) ---")
    print(f"Retrieval avg : {statistics.mean(retrievals):.1f}")
    print(f"Generation avg: {statistics.mean(generations):.1f}")
    print(f"Total avg     : {statistics.mean(totals):.1f}")


if __name__ == "__main__":
    main()
