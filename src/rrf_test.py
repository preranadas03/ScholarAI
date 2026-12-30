import math

from src.hybrid_search import reciprocal_rank_fusion


def passage(chunk_id, score):

    return {
        "chunk_id": chunk_id,
        "source": "test.pdf",
        "page": 1,
        "text": f"Test passage {chunk_id}",
        "score": score
    }


dense = [
    passage("A", 0.85),
    passage("B", 0.80),
    passage("C", 0.75)
]

sparse = [
    passage("C", 15.0),
    passage("A", 12.0),
    passage("D", 10.0)
]

results = reciprocal_rank_fusion(
    dense,
    sparse,
    constant=60
)

assert len(results) == 4

print("PASS: Duplicate passages merged.")

expected_order = ["A", "C", "B", "D"]

actual_order = [
    item["chunk_id"]
    for item in results
]

assert actual_order == expected_order

print("PASS: Correct ranking order.")

expected_a = 1 / 61 + 1 / 62

assert math.isclose(
    results[0]["rrf_score"],
    expected_a
)

print("PASS: Correct RRF calculation.")

assert results[0]["dense_rank"] == 1

assert results[0]["sparse_rank"] == 2

print("PASS: Original ranks preserved.")

assert results[2]["sparse_rank"] is None

print("PASS: Missing retriever handled.")

dense_only = reciprocal_rank_fusion(
    dense,
    []
)

assert [
    item["chunk_id"]
    for item in dense_only
] == ["A", "B", "C"]

print("PASS: Empty sparse ranking handled.")

assert reciprocal_rank_fusion([], []) == []

print("PASS: Empty candidate lists handled.")

print("\n--- FUSED RANKING ---")

for item in results:

    print(
        item["rank"],
        item["chunk_id"],
        round(item["rrf_score"], 6)
    )

print("\nAll 7 RRF tests passed.")
