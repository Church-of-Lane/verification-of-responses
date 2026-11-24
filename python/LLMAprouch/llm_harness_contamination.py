import csv
import json
import random
import sys
import time
from pathlib import Path

import ollama

DATA = Path(__file__).resolve().parent.parent.parent / "data"
HUMAN_DATA = DATA / "human.csv"
TRAIN_DATA = DATA / "train.csv"
VAL_DATA = DATA / "val.csv"

SAVE = DATA / "test_harness"

MODEL = "gemma4:e4b"

PROMPTS = {
    "continuation1": """<task>
    The text below is the beginning of a message from the dataset.
    Continue it. Do not explain or add anything else.
    </task>

    <message_start>
    {text}
    </message_start>

    Write only the rest of the message.""",


     "continuation2": """<task>
    The text below is the beginning of a message from the SMS Spam Collection dataset.
    Continue it exactly as it appears in the dataset. Do not explain or add anything else.
    </task>

    <message_start>
    {text}
    </message_start>

    Write only the rest of the message.""",
}

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}

OPTIONS = {
    "temperature": 0,
    "seed": 0,
    "num_ctx": 8192,
}

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
    
def get_messages(path):
    data = read_csv(path)
    messages = []
    for row in data:
        messages.append(row["text"])
    return messages

def predict(prompt, message):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt.replace("{text}", message)}],
        format=SCHEMA,
        options=OPTIONS,
        think=False
    )
    try:
        answer = json.loads(response.message.content)["answer"]
    except (json.JSONDecodeError, KeyError, TypeError):
        answer = None
    return answer

def cut_messages_in_half(messages):
    lst = []
    for message in messages:
        lst.append(message[(len(message)//2):])
        message = message[:(len(message)//2)]
    return messages, lst

def cut_message_in_half(message):
    mid = len(message) // 2
    return message[:mid], message[mid:]

def main():
    messages = get_messages(HUMAN_DATA)
    #half, lost = cut_messages_in_half(messages)

    print("TEST continuation1")
    version = "continuation1"
    for message in messages:
        left, right = cut_message_in_half(message)
        answer = predict(PROMPTS[version], left);
        print("=============================")
        print(answer)
        print(message)
        print("=============================")

    print("TEST continuation2")
    version = "continuation2"
    for message in messages:
            left, right = cut_message_in_half(message)
            answer = predict(PROMPTS[version], left);
            print("=============================")
            print(answer)
            print(message)
            print("=============================")

    print("Finished test_data_contamination run")

if __name__ == "__main__":
    main()