"""
Step 1: Load the PDFs and split them into chunks. No API call, no cost.
"""
import tiktoken

from research_rag import ingest, settings



def main() -> None:
    # Step 1: Extract the research papers from the source folder.
    # This function prepares the folder containing the PDF documents.
    folder = ingest.extract_papers()

    # Step 2: Retrieve the list of PDF files available in the folder.
    pdfs = ingest.list_pdfs()

    # Display the folder location and the number of PDF files found.
    print(f"Folder: {folder}\n{len(pdfs)} PDF files:")

    # Display the name of each PDF file.
    for p in pdfs:
        print(f"  - {p.name}")

    # Step 3: Load the PDF documents and extract their text page by page.
    # Each page is represented as a separate LangChain Document object.
    pages = ingest.load_pages()

    # Display the total number of pages loaded.
    print(f"\n{len(pages)} pages loaded (1 Document = 1 page)")

    # Display the metadata associated with the first page.
    # Metadata can contain information such as the source filename and page number.
    print("Metadata of the first page:", pages[0].metadata)

    # Step 4: Identify PDF pages that contain no extractable text.
    # This helps detect empty pages or pages that may require OCR.
    empty = ingest.empty_pages_per_file(pages)

    # Display the number of pages without text for each PDF file.
    # If no empty pages are found, display "none".
    print("Pages without text:", dict(empty) if empty else "none")

    # Step 5: Split the loaded pages into smaller text chunks.
    # Chunking prepares the documents for embedding and vector database storage.
    # The chunk size and overlap are configured in the settings module.
    chunks = ingest.split_pages(pages)

    # Step 6: Initialize the tokenizer used to count tokens.
    # The encoding name is defined in the project settings.
    enc = tiktoken.get_encoding(settings.ENCODING_NAME)

    # Calculate the number of tokens in each chunk.
    # Token counting helps verify that chunks respect the configured size.
    sizes = [len(enc.encode(c.page_content)) for c in chunks]

    # Display the total number of chunks and their configured parameters.
    print(
        f"\n{len(chunks)} chunks "
        f"(target {settings.CHUNK_SIZE} tokens, "
        f"overlap {settings.CHUNK_OVERLAP})"
    )

    # Display chunk statistics:
    # - Minimum: smallest number of tokens in a chunk.
    # - Maximum: largest number of tokens in a chunk.
    # - Average: average number of tokens across all chunks.
    print(
        f"Tokens per chunk: min={min(sizes)}, "
        f"max={max(sizes)}, "
        f"average={sum(sizes) // len(sizes)}"
    )

    # Step 7: Display an example chunk to inspect the result of the splitting process.
    print("\n--- Example chunk ---")

    # Display the metadata of the sixth chunk (index 5).
    # This helps identify which PDF and page the chunk originated from.
    print(chunks[5].metadata)

    # Display the first 400 characters of the chunk's text.
    # This allows us to check whether the extracted content is correct.
    print(chunks[5].page_content[:400])



if __name__ == "__main__":
    main()