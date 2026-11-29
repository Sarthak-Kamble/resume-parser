import os

import json

from pathlib import Path

from groq import Groq

from pydantic import BaseModel, Field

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

role = "user"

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

def get_jd_text(txt_file_path: str) -> str:
    # Clean quotes if dragged and dropped into terminal
    jd_path = txt_file_path.strip().strip('"').strip("'")

    # Check the cleaned 'jd_path' instead of the raw 'txt_file_path'
    if not os.path.exists(jd_path):
        raise FileNotFoundError(f"Job Description text file not found at: {jd_path}")

    full_text = []
    
    # Using 'with' ensures the file closes cleanly after reading
    with pymupdf.open(jd_path) as doc:
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                full_text.append(text)

    raw_text = "\n".join(full_text)
    return re.sub(r'\n{3,}', '\n\n', raw_text)


# * Pydantic Schemas
class WorkExperience(BaseModel):
    role: str = Field(description="Job title")
    company: str = Field(description="Company name")
    duration_months: int = Field(description="Total duration in months")
    responsibilities: list[str] = Field(
        default_factory=list,
        description="Key achievements and daily responsibilities"
    )

class ResumeSchema(BaseModel):
    full_name: str
    total_experience: float = Field(description="Total years of professional experience")
    hard_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Technical skills, tools, frameworks, and programming languages"
        ),        
    )
    soft_skills: list[str] = Field(
        default_factory=list,
        description="Communication, leadership, etc."
    )
    certifications: list[str] = Field(default_factory=list)
    education: list[str] = Field(
        default_factory=list, description="Degrees, majors, and institutions"
    )
    experience: list[WorkExperience] = Field(default_factory=list)

class JobDescription(BaseModel):
    job_title: str
    min_experience: float = Field(
        default=0.0, description="Minimum required years of experience"
    )
    must_have_skills: list[str] = Field(
        default_factory=list,
        description="Mandatory technical or domain skills"
    )
    nice_to_have_skills: list[str] = Field(
        default_factory=list,
        description="Preferred or bonus skills"
    )
    key_responsibilities: list[str] = Field(default_factory=list)

class ProfileMatch(BaseModel):
    match_percentage: int = Field(
      ge=0, le=100, description="Overall match score from 0 to 100"
    )
    matched_skills: list[str] = Field(
        default_factory=list, description="Required skills found in the resume"
    )
    missing_must_have_skills: list[str] = Field(
        default_factory=list,
        description="Required skills missing from the resume",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Reasons why the candidate is a good fit",
    )
    gaps: list[str] = Field(
        default_factory=list, description="Experience or skill gaps"
    )
    summary: str = Field(
        description="Brief 2-3 sentence hiring recommendation summary"
    )

response_format = {
    "type": "json_object"
}

# * Reusable LLM Helper Function

def run_structured_llm(sys_instruction: str, user_content: str, schema_cls):
    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)

    full_system_prompt = f"""{sys_instruction}

    **Output Constraints:**
    - Return ONLY valid JSON matching the schema below.
    - Do not include Markdown code blocks, explanations, or extra text.
    - If a field is missing, use appropriate empty defaults ([], "", 0.0).

    **JSON Schema:**
    {schema_json}
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": full_system_prompt},
            {"role": "user", "content": user_content}
        ],
        response_format=response_format,
        # Low temperature for consistent extraction & scoring
        temperature=0.1
    )

    raw_json = response.choices[0].message.content

    return schema_cls.model_validate_json(raw_json)

# * Executing 3-Step Pipeline

if __name__ == "__main__":
    # * Step 1: Extracting data from the Job Description/HR list .txt file

    jd_path = input("Enter the path for Job Description or HR List (.txt) file: ")

    resume_path = input("Enter resume path: ")

    # Data Extracted from the JD text file
    raw_jd_data = get_jd_text(jd_path)

    # Data extracted from uploaded resume
    raw_resume_data = extract_resume_data(resume_path)

    # * Step 1: Parse Job Description
    print("\n [1/3] Parsing Job Description...")

    jd_system_prompt = (
        "You are an expert HR job description parser. Extract the job title, "
        "minimum experience required, must-have skills, nice-to-have skills, and "
        "key responsibilities strictly from the provided text."
    )

    parsed_jd: JobDescription = run_structured_llm(
        sys_instruction=jd_system_prompt,
        user_content=f"Extract structured details from this Job Description:\n\n{raw_jd_data}",
        schema_cls=JobDescription
    )

    # * Step 2: Parse Resume 

    print("\n [2/3] Parsing Resume...")

    resume_system_prompt = (
        "You are an expert resume information extraction system. Extract all "
        "candidate details, skills, education, and work experience strictly from "
        "the provided text without fabricating or assuming details."
    )

    parsed_resume = ResumeSchema = run_structured_llm(
        sys_instruction=resume_system_prompt,
        user_content=f"Extract structured details from this Resume:\n\n{raw_resume_data}",
        schema_cls=ResumeSchema
    )

    # * Step 3: Compare & Score

    print("\n [3/3] Evaluating Profile Match...")

    match_system_prompt = """
        You are an expert technical recruiter and hiring evaluator. Compare the candidate's structured resume against the structured Job Description.

        Scoring Guidelines:
        - Weight must-have skills and core responsibilities highest (60%).
        - Weight years of relevant experience and domain alignment second (25%).
        - Weight nice-to-have skills, education, and certifications third (15%).
        - Recognize equivalent technologies (e.g., PostgreSQL satisfies SQL; AWS/GCP satisfies cloud experience).
        - Be objective and strict: deduct points heavily if core must-have skills are completely absent."""

    comparison_input = f"""### JOB DESCRIPTION (STRUCTURED):
    {parsed_jd.model_dump_json(indent=2)}

    ### CANDIDATE RESUME (STRUCTURED):
    {parsed_resume.model_dump_json(indent=2)}
    """

    match_result: ProfileMatch = run_structured_llm(
        sys_instruction=match_system_prompt,
        user_content=comparison_input,
        schema_cls=ProfileMatch,
    )

    # Final Output

    print("\n ---------------------- Final Match Report ----------------------")
    print(match_result.model_dump_json(indent=2))
