from pypdf import PdfReader
from pathlib import Path

def extract_text_from_pdf(pdf_path):
    """
    Takes a path to a PDF, returns its full text as one string.
    """
    document=[]
    reader=PdfReader(pdf_path)

    for page in reader.pages:
        text=page.extract_text()
        document.append(text)

    return document


    

def main():
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    pdf_files = list(raw_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)}PDFs")



    for pdf_path in pdf_files:
        pages = extract_text_from_pdf(pdf_path)
        print(f"{pdf_path.name}: {len(pages)} pages extracted")
        # Save each doc's text as its own .txt file in data/processed/
        text="\n\n--- Page Break ---\n\n".join(pages)
        output_path = processed_dir / (pdf_path.stem + ".txt")
        output_path.write_text(text)


        # so you can actually open and read what got extracted


if __name__ == "__main__":
    main()