from pathlib import Path

from dataset import process_dataset, shuffle_and_split
from classifiers import evaluate_classifiers

CSV_PATH = Path(__file__).parent / "data/tic-tac-toe.csv"
N_RODADAS = 10


def main():
    removed = None

    results_avg = {}
    for seed in range(N_RODADAS):
        df, original_length, new_length = process_dataset(CSV_PATH)
        if removed is None:
            removed = original_length - new_length

        train_df, test_df = shuffle_and_split(df, train_ratio=0.8, random_state=seed)

        results = evaluate_classifiers(train_df, test_df)
        for name, acc in results.items():
            results_avg[name] = results_avg.get(name, 0) + acc

    for name, acc in results_avg.items():
        results_avg[name] = acc / N_RODADAS

    print(results_avg)
    print(removed)


if __name__ == "__main__":
    main()
