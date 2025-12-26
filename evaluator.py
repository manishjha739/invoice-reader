import re

# ===============================
# Normalization helpers
# ===============================
def normalize_number(s):
    if not s:
        return None
    s = str(s)
    s = s.replace("$", "").replace(" ", "")
    s = s.replace(",", "")
    return s.strip()


def normalize_text(s):
    if s is None:
        return None

    if isinstance(s, dict):
        # Handle {"value": "...", "confidence": 0.x}
        s = s.get("value")

    if not isinstance(s, str):
        s = str(s)

    if s.strip() == "":
        return None

    s = re.sub(r"[\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def compare_values(gt, pred):
    gt = normalize_text(gt)
    pred = normalize_text(pred)

    if gt is None and pred is None:
        return "correct"
    if gt is None and pred is not None:
        return "hallucination"
    if gt is not None and pred is None:
        return "missing"

    return "correct" if gt == pred else "incorrect"


# ===============================
# Field count logic
# ===============================
def compute_total_fields(ground_truth):
    invoice_fields = len(ground_truth.get("invoice", {}))
    item_fields = len(ground_truth.get("items", [])) * 3
    subtotal_fields = len(ground_truth.get("subtotal", {}))
    payment_fields = len(ground_truth.get("payment_instructions", {}))

    # ❗ Exclude account_number from evaluation
    if "account_number" in ground_truth.get("payment_instructions", {}):
        payment_fields -= 1

    return invoice_fields + item_fields + subtotal_fields + payment_fields


# ===============================
# Main evaluator
# ===============================
def evaluate_models(model_outputs, ground_truth):
    ERROR_WEIGHTS = {
        "incorrect": 1.0,
        "missing": 1.2,
        "hallucination": 1.5
    }

    TOTAL_FIELDS = compute_total_fields(ground_truth)
    results = []

    for model_name, model_data in model_outputs.items():
        errors = []
        error_fields = set()
        hallucinated = set()
        missing = set()
        incorrect = set()
        weighted_error_sum = 0.0

        def check(field, gt, pred):
            nonlocal weighted_error_sum

            # 🔥 Ignore missing account_number
            if field == "payment_instructions.account_number":
                if pred is None or str(pred).strip() == "":
                    return

            result = compare_values(gt, pred)
            if result == "correct":
                return

            error_fields.add(field)

            if result == "hallucination":
                hallucinated.add(field)
            elif result == "missing":
                missing.add(field)
            else:
                incorrect.add(field)

            weighted_error_sum += ERROR_WEIGHTS[result]

            errors.append({
                "field": field,
                "ground_truth": gt,
                "predicted": pred,
                "error_type": result
            })

        # ---------------------------
        # Invoice
        # ---------------------------
        for k in ground_truth.get("invoice", {}):
            check(
                f"invoice.{k}",
                ground_truth["invoice"].get(k),
                model_data.get("invoice", {}).get(k)
            )

        # ---------------------------
        # Items
        # ---------------------------
        max_items = max(
            len(ground_truth.get("items", [])),
            len(model_data.get("items", []))
        )

        for i in range(max_items):
            gt_item = ground_truth.get("items", [])
            gt_item = gt_item[i] if i < len(gt_item) else {}

            md_item = model_data.get("items", [])
            md_item = md_item[i] if i < len(md_item) else {}

            for k in ["description", "quantity", "total_price"]:
                check(
                    f"items[{i}].{k}",
                    gt_item.get(k),
                    md_item.get(k)
                )

        # ---------------------------
        # Subtotal
        # ---------------------------
        for k in ["tax", "discount", "total"]:
            check(
                f"subtotal.{k}",
                ground_truth.get("subtotal", {}).get(k),
                model_data.get("subtotal", {}).get(k)
            )

        # ---------------------------
        # Payment
        # ---------------------------
        for k in ["due_date", "bank_name", "account_number", "payment_method"]:
            check(
                f"payment_instructions.{k}",
                ground_truth.get("payment_instructions", {}).get(k),
                model_data.get("payment_instructions", {}).get(k)
            )

        correct_fields = TOTAL_FIELDS - len(error_fields)
        incorrect_rate = len(incorrect) / TOTAL_FIELDS
        missing_rate = len(missing) / TOTAL_FIELDS
        hallucination_rate = len(hallucinated) / TOTAL_FIELDS

        weighted_error_score = (
            incorrect_rate * ERROR_WEIGHTS["incorrect"] +
            missing_rate * ERROR_WEIGHTS["missing"] +
            hallucination_rate * ERROR_WEIGHTS["hallucination"]
        )

        results.append({
            "model": model_name,
            "total_fields": TOTAL_FIELDS,
            "correct_fields": correct_fields,
            "field_accuracy": round(correct_fields / TOTAL_FIELDS, 4),
            "hallucination_rate": round(hallucination_rate, 4),
            "missing_rate": round(missing_rate, 4),
            "incorrect_rate": round(incorrect_rate, 4),
            "extraction_reliability": round(max(0, 1 - weighted_error_score), 4),
            "errors": errors
        })

    return results
