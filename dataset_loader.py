from sklearn.datasets import fetch_20newsgroups

def load_dataset():

    dataset = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes")
    )

    texts = dataset.data
    labels = dataset.target

    return texts, labels