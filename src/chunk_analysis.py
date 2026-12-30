import pandas as pd
import matplotlib.pyplot as plt

from src.document_loader import load_documents
from src.preprocessing import preprocess_documents
from src.chunking import chunk_documents, CHUNK_SIZE


def analyze_chunks(chunks):

    df = pd.DataFrame(chunks)

    if df.empty:
        print("No chunks available for analysis.")
        return

    print("\n--- CHUNK LENGTH STATISTICS ---\n")

    print(df["char_count"].describe())

    print("\n--- CHUNKS PER PAPER ---\n")

    paper_stats = df.groupby("source").agg(
        total_chunks=("chunk_id", "count"),
        min_length=("char_count", "min"),
        max_length=("char_count", "max"),
        avg_length=("char_count", "mean")
    )

    print(paper_stats.round(2))

    print("\n--- SHORT CHUNK ANALYSIS ---")

    for threshold in [10, 50, 100, 200]:

        count = (df["char_count"] < threshold).sum()

        percentage = count / len(df) * 100

        print(
            f"Below {threshold} characters: "
            f"{count} ({percentage:.2f}%)"
        )

    print("\n--- 10 SHORTEST CHUNKS ---\n")

    shortest_chunks = df.nsmallest(10, "char_count")

    for _, chunk in shortest_chunks.iterrows():

        print("Chunk ID:", chunk["chunk_id"])
        print("Length:", chunk["char_count"])
        print("Text:", repr(chunk["text"]))
        print("-" * 50)

    print("\n--- INTEGRITY CHECKS ---")

    print(
        "Duplicate chunk IDs:",
        df["chunk_id"].duplicated().sum()
    )

    print(
        "Duplicate text occurrences:",
        df["text"].duplicated().sum()
    )

    print(
        "Empty chunks:",
        df["text"].str.strip().eq("").sum()
    )

    print(
        "Oversized chunks:",
        (df["char_count"] > CHUNK_SIZE).sum()
    )

    invalid_pages = (
        (df["page"] < 1) |
        (df["page"] > df["total_pages"])
    )

    print(
        "Invalid page numbers:",
        invalid_pages.sum()
    )

    print(
        "Incorrect character counts:",
        (df["text"].str.len() != df["char_count"]).sum()
    )

    return df


def visualize_chunks(df):

    if df is None or df.empty:
        return

    # Histogram of chunk lengths

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["char_count"],
        bins=20,
        edgecolor="black"
    )

    plt.title("Distribution of Chunk Lengths")
    plt.xlabel("Chunk Length (Characters)")
    plt.ylabel("Number of Chunks")
    plt.tight_layout()

    plt.show()

    # Number of chunks per paper

    plt.figure(figsize=(8, 5))

    df["source"].value_counts().plot(
        kind="bar",
        edgecolor="black"
    )

    plt.title("Number of Chunks per Research Paper")
    plt.xlabel("Research Paper")
    plt.ylabel("Number of Chunks")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    documents = load_documents()

    processed_documents = preprocess_documents(documents)

    chunks = chunk_documents(processed_documents)

    df = analyze_chunks(chunks)

    visualize_chunks(df)