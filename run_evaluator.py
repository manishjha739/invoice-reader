import os
import json
import pandas as pd
from create_json import extract_invoice_json
from evaluator import evaluate_models

IMG_DIR = r"C:\Users\manish.j.jha\OneDrive - Accenture\Desktop\Invoice reader\new_data\batch1_1"
CSV_PATH = r"C:\Users\manish.j.jha\OneDrive - Accenture\Desktop\Invoice reader\new_data\batch1_1.csv"

df_gt = pd.read_csv(CSV_PATH)


def print_model_errors(errors):
    if not errors:
        print("✅ No mistakes found")
        return

    print("\n❌ MISTAKES FOUND:\n")

    for i, e in enumerate(errors, 1):
        print(f"{i}. Field      : {e['field']}")
        print(f"   Error Type : {e['error_type'].upper()}")
        print(f"   Ground Truth:")
        print(f"     {e['ground_truth']}")
        print(f"   Model Output:")
        print(f"     {e['predicted']}")
        print("-" * 60)


def evaluate_image(image_name):
    print("=" * 80)
    print(f"IMAGE: {image_name}")
    print("=" * 80)

    # ---- Ground Truth ----
    row = df_gt[df_gt["File Name"] == image_name].iloc[0]
    ground_truth = json.loads(row["Json Data"])

    # print("\n📌 GROUND TRUTH\n")
    # print(json.dumps(ground_truth, indent=2))

    # ---- Model Outputs ----
    model_outputs = extract_invoice_json(
        os.path.join(IMG_DIR, image_name)
    )

    # print("\n📌 MODEL OUTPUTS\n")
    # print(json.dumps(model_outputs, indent=2))

    # ---- Evaluation ----
    results = evaluate_models(model_outputs, ground_truth)

    print("\n" + "=" * 80)
    print("📊 EVALUATION RESULTS")
    print("=" * 80)

    for r in results:
        print("\n" + "-" * 60)
        print(f"MODEL: {r['model']}")
        print("-" * 60)
        print(f"Total Fields        : {r['total_fields']}")
        print(f"Correct Fields      : {r['correct_fields']}")
        print(f"Field Accuracy      : {r['field_accuracy'] * 100:.2f}%")
        print(f"Missing Rate        : {r['missing_rate'] * 100:.2f}%")
        print(f"Hallucination Rate  : {r['hallucination_rate'] * 100:.2f}%")
        print(f"Extraction Reliability : {r['extraction_reliability'] * 100:.2f}%")

        print_model_errors(r["errors"])

    return pd.DataFrame(results)


if __name__ == "__main__":

    image_names = df_gt["File Name"].tolist()[:40]

    all_dfs = []  # store results from each image

    for img_name in image_names:
        df = evaluate_image(img_name)

        # Add image name column
        df["image_name"] = img_name

        # Append to list
        all_dfs.append(df)

    # Combine all image results into one DataFrame
    final_df = pd.concat(all_dfs, ignore_index=True)

    print("\n" + "=" * 80)
    print("📈 SUMMARY TABLE (ALL IMAGES)")
    print("=" * 80)

    cols = [
        "image_name",
        "model",
        "field_accuracy",
        "missing_rate",
        "hallucination_rate",
        "extraction_reliability"
    ]

    print(final_df[cols].to_string(index=False))
    final_df.to_excel("batch_evaluation_results.xlsx", index=False)


# if __name__ == "__main__":
#     image_names = df_gt["File Name"].tolist()[:5]
#     for i in image_names:
#         print
#     df = evaluate_image("batch1-0455.jpg")
#     print("\n" + "=" * 80)
#     print("📈 SUMMARY TABLE")
#     print("=" * 80)
#     cols = [
#         "model",
#         "field_accuracy",
#         "missing_rate",
#         "hallucination_rate",
#         "extraction_reliability"
#     ]

#     print(df[cols].to_string(index=False))
