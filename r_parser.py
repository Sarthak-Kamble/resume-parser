import os

import json

from pathlib import Path

from groq import Groq

from pydantic import BaseModel

from dotenv import load_dotenv

import re

# Library to read PDF
import pymupdf


load_dotenv()

groq_api_key = os.getenv("GROQ_TEST_API_KEY")

# * API Key check 
if not groq_api_key:
    raise ValueError('GROQ API Key is not accessible')

client = Groq(api_key=groq_api_key)

# * LLM Model
model = "openai/gpt-oss-120b"

def extract_resume_data(pdf_path: str) -> str:
    # Clean quotes if dragged and dropped into terminal
    pdf_path = pdf_path.strip().strip('"').strip("'")
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Resume not found at: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    full_text = []

    for page in doc:
        # Each block is a tuple: (x0, y0, x1, y1, "text", block_no, block_type)
        blocks = page.get_text("blocks")

        for block in blocks:
            # block[6] == 0 ensures it's a text block (1 = image block)
            if block[6] == 0:
                text = block[4].strip()
                if text:
                    full_text.append(text)

    raw_text = "\n".join(full_text)
    return re.sub(r'\n{3,}', '\n\n', raw_text)

resume_path = input("Enter resume path: ")

print(f"-------------------------------------------------------------------------------------")
print(f"Resume Path: {resume_path}")
print(f"-------------------------------------------------------------------------------------")

# class ResumeStructure:
#     name: str
#     contact_number: int
#     skills: str


# Data extracted from uploaded resume
data = extract_resume_data(resume_path)

print(data)
