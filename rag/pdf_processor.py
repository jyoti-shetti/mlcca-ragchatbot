import fitz


def extract_text_from_pdf(pdf_path):

    document = fitz.open(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        if text.strip():

            extracted_pages.append({
                "text": text,
                "page": page_number + 1
            })

    document.close()

    return extracted_pages


def create_chunks(pages, chunk_size=1000, overlap=200):

    chunks = []

    for page_data in pages:

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "page": page_data["page"]
                })

            start += chunk_size - overlap

    return chunks