import base64
import os
import json
from openai import AzureOpenAI
from prompts import INVOICE_EXTRACTION_PROMPT, INVOICE_EXTRACTION_PROMPT_LLM_ONLY
from evaluator_utils import FEW_SHOT_EXAMPLES
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from azure.core.pipeline.transport import RequestsTransport
import certifi
import urllib3

# =============================
# Azure Document Intelligence
# =============================
os.environ["AZURE_DISABLE_CONNECTION_VERIFICATION"] = "true"

DI_ENDPOINT = "DI-Endpoint"
DI_KEY = "DI-Key"

transport = RequestsTransport(connection_verify=False)  

di_client = DocumentIntelligenceClient(
    endpoint=DI_ENDPOINT,
    credential=AzureKeyCredential(DI_KEY),
    transport=transport
)

# =============================
# Azure OpenAI
# =============================
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

aoai_client = AzureOpenAI(
    azure_endpoint="OpenAI-Endpoint",
    api_key="OpenAI-Key",
    api_version="2024-02-15-preview"
)

MODELS = ["gpt-4.1"]

# =============================
# Azure DI helpers
# =============================
def extract_invoice_di(image_path):
    """Extract invoice using Azure DI"""
    with open(image_path, "rb") as f:
        poller = di_client.begin_analyze_document(
            model_id="prebuilt-invoice",
            body=f
        )
    return poller.result()


# =============================
# GPT helpers
# =============================
def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# =============================
# Unified extractor
# =============================
def extract_invoice_json(image_path):
    outputs = {}

    image_b64 = encode_image(image_path)

    # =============================
    # Azure DI → LLM path (LIMITED MODELS)
    # =============================
    di_result = extract_invoice_di(image_path)
    raw_di = [doc.as_dict() for doc in di_result.documents]

    DI_LLM_MODELS = ["gpt-4.1"]
    LLM_ONLY_MODELS = ["gpt-4.1", "gpt-4o"]

    for model in DI_LLM_MODELS:

        messages_di = [
            {"role": "system", "content": "You extract structured invoice data from documents or images."},
            {"role": "user", "content": INVOICE_EXTRACTION_PROMPT}
        ]

        for ex in FEW_SHOT_EXAMPLES:
            messages_di.append({"role": "assistant", "content": ex})

        messages_di.append({
            "role": "user",
            "content": (
                "Extract invoice JSON from this Document Intelligence output "
                "and align it with the JSON schema.\n\n"
                f"Document Intelligence output:\n{json.dumps(raw_di, indent=2)}"
            )
        })

        messages_di.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "Image reference for context:"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
            ]
        })

        response_di = aoai_client.chat.completions.create(
            model=model,
            messages=messages_di,
            temperature=0
        )

        try:
            outputs[f"{model}_di"] = json.loads(
                response_di.choices[0].message.content
            )
        except Exception:
            outputs[f"{model}_di"] = {
                "error": "Invalid JSON from GPT (DI path)",
                "raw_output": response_di.choices[0].message.content
            }

    # =============================
    # LLM-only path (MULTIPLE MODELS)
    # =============================
    for model in LLM_ONLY_MODELS:

        messages_llm_only = [
            {"role": "system", "content": "You extract structured invoice data from images."},
            {"role": "user", "content": INVOICE_EXTRACTION_PROMPT_LLM_ONLY}
        ]

        for ex in FEW_SHOT_EXAMPLES:
            messages_llm_only.append({"role": "assistant", "content": ex})

        messages_llm_only.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract invoice JSON from this image:"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
            ]
        })

        response_llm_only = aoai_client.chat.completions.create(
            model=model,
            messages=messages_llm_only,
            temperature=0
        )

        try:
            outputs[f"{model}_llm_only"] = json.loads(
                response_llm_only.choices[0].message.content
            )
        except Exception:
            outputs[f"{model}_llm_only"] = {
                "error": "Invalid JSON from GPT (LLM-only path)",
                "raw_output": response_llm_only.choices[0].message.content
            }

    return outputs

# =============================
# Example usage
# =============================
if __name__ == "__main__":
    image_file = "invoice_example.jpg"
    extracted = extract_invoice_json(image_file)
    print(json.dumps(extracted, indent=2))

