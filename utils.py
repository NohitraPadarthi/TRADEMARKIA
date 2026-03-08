from sklearn.datasets import fetch_20newsgroups

def load_dataset():
    data = fetch_20newsgroups(
        subset='all',
        remove=('headers', 'footers', 'quotes')
    )

    documents = data.data
    labels = data.target
    target_names = data.target_names

    return documents, labels, target_names