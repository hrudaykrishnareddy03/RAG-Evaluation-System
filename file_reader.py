from pymupdf import open 
import re 
from typing import List
from pathlib import Path


def extract_paragraphs(pdf_path: str | Path) -> List[str]:
    """This function takes pdf path and return an array of paragraphs"""

    docs = open(pdf_path)
    paragraphs = []

    for each_page in docs:
        #Getting each page in docs
        blocks = each_page.get_text("blocks") 

        # sort blocks from top to bottom
        blocks = sorted(blocks, key=lambda b:(b[1], b[0]))

        for block in blocks:
            text = block[4]

            #replace line breaks inside paragraph with spaces

            text = re.sub(r"\r+", " ", text).strip()

            if text:
                paragraphs.append(text)
    return paragraphs


#print(extract_paragraphs("../pdfs/Penguins_ACL.pdf"))