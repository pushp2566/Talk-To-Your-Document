import os
from Model_File import create_model
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser


def file_type_detector(input_text):
    clean_input = input_text.strip().lower()
    
    # Fast path detection for standard file extensions and web links
    if clean_input.endswith('.pdf'):
        return "PDF"
    elif clean_input.endswith('.csv'):
        return "CSV"
    elif clean_input.endswith('.xlsx') or clean_input.endswith('.xls'):
        return "EXCEL"
    elif clean_input.endswith('.txt'):
        return "TEXT"
    elif clean_input.startswith("http://") or clean_input.startswith("https://"):
        return "LINK"

    # LLM classification fallback for non-standard links or filenames
    identifying_llm = create_model()

    system_message = SystemMessagePromptTemplate.from_template(
        "You are a strict classifier that returns only the type of data source in one word: PDF, CSV, EXCEL, TEXT, or LINK. "
        "If the input is a pure web link then return LINK. "
        "If the input is a web link but is ending with extensions like .csv, .xlsx, etc., then return the extension. "
        "Do not return BLOG, ARTICLE, or any other type. Return only: PDF, CSV, EXCEL, TEXT, or LINK."
    )
    human_message = HumanMessagePromptTemplate.from_template("{input}")
    
    prompt_to_identify = ChatPromptTemplate.from_messages([system_message, human_message])
    parser_to_identify = StrOutputParser()
    identifying_agent = prompt_to_identify | identifying_llm | parser_to_identify

    raw_file_type = identifying_agent.invoke({"input": input_text})
    
    # Sanitize LLM output
    clean_type = raw_file_type.strip().upper().replace(".", "").replace("'", "").replace('"', '')
    for valid_type in ["PDF", "CSV", "EXCEL", "TEXT", "LINK"]:
        if valid_type in clean_type:
            return valid_type

    return clean_type



