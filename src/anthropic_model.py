import anthropic
import time
import pandas as pd
import json
from collections import defaultdict

from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

client = anthropic.Anthropic()


VALID_LABELS = {"left", "center", "right"}
MAX_TOKENS = 1024
MESSAGE_BATCH_ID = [
    "msgbatch_015C62gShVRkyL6H3gGTWnkZ",
    "msgbatch_01QRLu6Yth1mXyNXWX6UnJgv",
]

test_df = pd.read_csv("../data/processed/test.csv")
ground_truth = test_df["label"].tolist()
article_text = test_df["clean_text"].to_numpy()


def create_requests():
    classification_requests = []

    for i, text in enumerate(article_text):
        new_request = Request(
            custom_id=f"test_article_{i}",
            params=MessageCreateParamsNonStreaming(
                model="claude-sonnet-4-6",
                max_tokens=MAX_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": f"I will provide you with a processed news article. I'd like you to classify it as one of the following 3 categories: ['left', 'center', 'right']. Your response should only contain one word corresponding to the correct class label. \n<article text>\n'{text}'\n</end article text>",
                    }
                ],
            ),
        )

        classification_requests.append(new_request)

    return classification_requests


def check_token_counts():
    input_tokens = []
    for i, text in enumerate(article_text):
        message = client.messages.count_tokens(
            model="claude-sonnet-4-6",
            system="You are an NLP expert",
            messages=[
                {
                    "role": "user",
                    "content": f"I will provide you with a processed news article. I'd like you to classify it as one of the following 3 categories: ['left', 'center', 'right']. Your response should only contain one word corresponding to the correct class label. \n<article text>\n'{text}'\n</end article text>",
                }
            ],
        )

        data = message.model_dump_json()
        # breakpoint
        json_data = json.loads(data)
        input_tokens.append(json_data["input_tokens"])

        print(f"Processed article: {i}")

    tokens_exceeding_max = 0
    max_token_count = 0

    for token_count in input_tokens:
        max_token_count = max(max_token_count, token_count)
        if token_count > MAX_TOKENS:
            tokens_exceeding_max += 1

    print(f"{tokens_exceeding_max} input tokens that exceed {MAX_TOKENS} tokens")
    print(f"Largest input token count: {max_token_count}")


# NOTE: This actually sends a post request to Anthropic!
# classification_requests = create_requests()
# message_batch = client.messages.batches.create(requests=classification_requests)
# print(message_batch)


def check_batch_status(batch_id):
    message_batch = None
    while True:
        message_batch = client.messages.batches.retrieve(batch_id)
        if message_batch.processing_status == "ended":
            break

        print(f"Batch {MESSAGE_BATCH_ID} is still processing...")
        time.sleep(60)
    print(message_batch)


# check_batch_status(MESSAGE_BATCH_ID[0])
# check_batch_status(MESSAGE_BATCH_ID[1])


def retrieve_batch_results(batch_id):
    batch_results = {}
    for batch in client.messages.batches.results(batch_id):
        index = int(batch.custom_id.split("_")[-1])
        # if index == 44:
        #     breakpoint()
        response = batch.result.message.content
        if response:
            result = response[0].text
        else:
            result = "NaN"
        # print(f"Index: {index} result: {result}")
        batch_results[index] = result

    return batch_results


def evaluate_anthropic_results(batch_id, batch_results):
    y_true, y_prediction = [], []
    skipped = []

    for i, true_label in enumerate(ground_truth):
        if i not in batch_results:
            skipped.append((i, "missing from batched results"))
            continue

        prediction = batch_results[i]

        if prediction not in VALID_LABELS:
            skipped.append((i, f"{prediction} not a valid prediction"))
            prediction = "unknown"

        y_true.append(true_label)
        y_prediction.append(prediction)

    if skipped:
        print(f"Skipped {len(skipped)} examples")
        # NOTE: this is just more information but don't need it rn
        # for idx, reason in skipped:
        #     print(f"Skipped [{idx}]: {reason}")

    correct = sum(t == p for t, p in zip(y_true, y_prediction))
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0.0

    print(
        f"Overall Accuracy for batch ending in '{batch_id[-10:-1] + batch_id[-1]}': {round(accuracy, 4)}"
    )

    class_counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for t, p in zip(y_true, y_prediction):
        class_counts[t]["total"] += 1
        class_counts[t]["correct"] += int(t == p)

    print("\nPer-class accuracy:")
    for label in VALID_LABELS:
        counts = class_counts[label]
        acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0.0
        print(f"    {label}: {round(acc, 4)}  ({counts['correct']}/{counts['total']})")

    print()
    return accuracy


batch_1_results = retrieve_batch_results(MESSAGE_BATCH_ID[0])
batch_2_results = retrieve_batch_results(MESSAGE_BATCH_ID[1])

evaluate_anthropic_results(MESSAGE_BATCH_ID[0], batch_1_results)
evaluate_anthropic_results(MESSAGE_BATCH_ID[1], batch_2_results)


def main():
    print("ERROR: This model won't actually work unless you have my API key")
    print(
        'This file is kept in the repository purelyto show how the analysis was done for this "model"'
    )
    return


if __name__ == "__main__":
    main()
