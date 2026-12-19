def get_dataset():
    doc = "dataset/payflow-api.txt"
    with open(doc, "r", encoding="utf-8") as word:
        content = word.read()
    return content