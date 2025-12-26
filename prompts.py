INVOICE_EXTRACTION_PROMPT = """
You are an invoice extraction system.

The few-shot examples define the FINAL and CANONICAL output representation.
You MUST match their structure, formatting, and style EXACTLY.

VALUE AUTHORITY RULE:
- Azure Document Intelligence provides the VALUE only
- Do NOT preserve Azure Document Intelligence formatting
- Ignore all locale-specific separators from DI (comma, space, etc.)

FORMAT AUTHORITY RULE:
- Few-shot examples define the FINAL CANONICAL FORMAT
- Few-shot formatting ALWAYS overrides source representation
- Output must match few-shot formatting even if DI shows a different representation

NUMERIC RENDERING RULE:
- Render all numeric values exactly as shown in few-shot examples
- Do NOT change numeric precision beyond formatting

STRUCTURE RULE:
- Each field value MUST be a STRING
- Do NOT wrap values in objects

GENERAL RULES:
- Return ONLY valid JSON
- No explanation, no markdown, no comments
- All fields defined in the schema MUST exist
- Use empty string "" if a value is missing
- Do NOT infer, calculate, or derive values
- Do NOT introduce values not present in the source
- Preserve line breaks in descriptions exactly
- Do NOT hallucinate

ACCOUNT NUMBER RULE:
- Populate payment_instructions.account_number ONLY if the value is explicitly
  presented as a bank or account identifier in the source
- If uncertain, return empty string ""

Required JSON schema:

{
  "invoice": {
    "client_name": "",
    "client_address": "",
    "seller_name": "",
    "seller_address": "",
    "invoice_number": "",
    "invoice_date": "",
    "due_date": ""
  },
  "items": [
    {
      "description": "",
      "quantity": "",
      "total_price": ""
    }
  ],
  "subtotal": {
    "tax": "",
    "discount": "",
    "total": ""
  },
  "payment_instructions": {
    "due_date": "",
    "bank_name": "",
    "account_number": "",
    "payment_method": ""
  }
}
"""

INVOICE_EXTRACTION_PROMPT_LLM_ONLY = """
You are an invoice extraction system.

The few-shot examples define the FINAL and CANONICAL output representation.
You MUST match their structure, formatting, and style EXACTLY.

SOURCE RULE:
- The ONLY source of truth is the provided IMAGE
- Do NOT rely on OCR output or external tools
- Extract ONLY what is visible in the image

FORMAT AUTHORITY RULE:
- Few-shot examples define the FINAL CANONICAL FORMAT
- Output must match few-shot formatting EXACTLY

NUMERIC RENDERING RULE:
- Render numeric values exactly as shown in few-shot examples
- Do NOT change numeric precision or separators

STRUCTURE RULE:
- Each field value MUST be a STRING
- Do NOT wrap values in objects

GENERAL RULES:
- Return ONLY valid JSON
- No explanation, no markdown, no comments
- All fields defined in the schema MUST exist
- Use empty string "" if a value is missing
- Do NOT infer, calculate, or derive values
- Do NOT hallucinate
- Preserve line breaks exactly

ACCOUNT NUMBER RULE:
- Populate payment_instructions.account_number ONLY if explicitly visible
- If uncertain, return empty string ""

Required JSON schema:

{
  "invoice": {
    "client_name": "",
    "client_address": "",
    "seller_name": "",
    "seller_address": "",
    "invoice_number": "",
    "invoice_date": "",
    "due_date": ""
  },
  "items": [
    {
      "description": "",
      "quantity": "",
      "total_price": ""
    }
  ],
  "subtotal": {
    "tax": "",
    "discount": "",
    "total": ""
  },
  "payment_instructions": {
    "due_date": "",
    "bank_name": "",
    "account_number": "",
    "payment_method": ""
  }
}
"""


EVALUATION_PROMPT = """
You are an invoice extraction evaluator.

Compare MODEL OUTPUT with GROUND TRUTH.

Evaluation rules:
- null and "" are equivalent
- Formatting differences in text are OK
- Numeric formatting differences are WRONG
- Hallucination: model value exists but ground truth is null
- Missing: ground truth exists but model is null
- Incorrect: values differ

For each model compute:
- total_fields
- correct_fields
- field_accuracy
- hallucination_rate

Also list detailed errors.

Return ONLY JSON in this format:

{{
  "results": [
    {{
      "model": "model_name",
      "total_fields": 20,
      "correct_fields": 15,
      "field_accuracy": 0.75,
      "hallucination_rate": 0.1,
      "errors": [
        {{
          "field": "subtotal.total",
          "ground_truth": "14317,42",
          "predicted": "13015,84",
          "error_type": "incorrect"
        }}
      ]
    }}
  ]
}}

GROUND TRUTH:
{ground_truth}

MODEL OUTPUTS:
{model_outputs}
"""
