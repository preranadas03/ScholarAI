import json

from pathlib import Path
from collections import defaultdict


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed"
    / "validated_chunks.json"
)


class ContextExpander:

    def __init__(self, chunks_file=CHUNKS_FILE):

        with open(
            chunks_file,
            encoding="utf-8-sig"
        ) as file:

            self.chunks = json.load(file)

        self.chunks_by_id = {}

        self.page_groups = defaultdict(list)

        self.positions = {}

        for chunk in self.chunks:

            chunk_id = chunk["chunk_id"]

            if chunk_id in self.chunks_by_id:

                raise ValueError(
                    f"Duplicate chunk ID: {chunk_id}"
                )

            self.chunks_by_id[chunk_id] = chunk

            key = (
                chunk["source"],
                chunk["page"]
            )

            self.page_groups[key].append(chunk)

        for key, group in self.page_groups.items():

            group.sort(
                key=lambda item: (
                    item["chunk_index"],
                    item.get("subchunk_index", 0)
                )
            )

            for position, chunk in enumerate(group):

                self.positions[
                    chunk["chunk_id"]
                ] = (key, position)

    def expand(
        self,
        results,
        radius=1,
        max_chunks=12,
        max_text_chars=9000
    ):

        if radius < 0:

            raise ValueError(
                "Radius cannot be negative."
            )

        if max_chunks <= 0 or max_text_chars <= 0:

            raise ValueError(
                "Budgets must be positive."
            )

        expanded = []

        seen = set()

        used_chars = 0

        anchors = []

        def add_chunk(item):

            nonlocal used_chars

            chunk_id = item["chunk_id"]

            if chunk_id in seen:

                return False

            if len(expanded) >= max_chunks:

                return False

            text_length = len(item["text"])

            if (
                used_chars + text_length
                > max_text_chars
            ):

                return False

            expanded.append(item)

            seen.add(chunk_id)

            used_chars += text_length

            return True

        # Preserve original retrieval results first.

        for result in results:

            chunk_id = result["chunk_id"]

            if chunk_id not in self.positions:

                raise ValueError(
                    f"Unknown chunk ID: {chunk_id}"
                )

            item = dict(result)

            item["evidence_type"] = "retrieved"

            item["anchor_chunk_id"] = chunk_id

            item["neighbor_distance"] = 0

            if add_chunk(item):

                anchors.append(item)

        # Add nearest neighbors before distant ones.

        for distance in range(1, radius + 1):

            for anchor in anchors:

                key, position = self.positions[
                    anchor["chunk_id"]
                ]

                group = self.page_groups[key]

                for offset in (-distance, distance):

                    neighbor_position = (
                        position + offset
                    )

                    if not (
                        0 <= neighbor_position < len(group)
                    ):

                        continue

                    neighbor = dict(
                        group[neighbor_position]
                    )

                    neighbor["evidence_type"] = (
                        "neighbor"
                    )

                    neighbor["anchor_chunk_id"] = (
                        anchor["chunk_id"]
                    )

                    neighbor["neighbor_distance"] = (
                        distance
                    )

                    # Neighbors are not independently
                    # scored by the reranker.

                    neighbor["score"] = None

                    neighbor["reranker_score"] = None

                    add_chunk(neighbor)

        for rank, item in enumerate(expanded, 1):

            item["rank"] = rank

        return {
            "results": expanded,

            "radius": radius,

            "original_count": len(results),

            "retained_anchor_count": len(anchors),

            "expanded_count": len(expanded),

            "neighbor_count": sum(
                item["evidence_type"] == "neighbor"
                for item in expanded
            ),

            "text_characters": used_chars,

            "max_chunks": max_chunks,

            "max_text_chars": max_text_chars
        }
