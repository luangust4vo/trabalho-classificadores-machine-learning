from pathlib import Path

from dataset import load_data, remove_invalid_rows, process_dataset, shuffle_and_split
from classifiers import evaluate_classifiers

CSV_PATH = Path(__file__).parent / "data/tic-tac-toe.csv"
N_RODADAS = 10


def main():
    removed = None

    df, original_length = load_data(CSV_PATH)
    df, new_length = remove_invalid_rows(df)
    removed = original_length - new_length

    results_avg = {}
    for seed in range(N_RODADAS):
        processed_df = process_dataset(df.copy())
        train_df, test_df = shuffle_and_split(
            processed_df, train_ratio=0.8, random_state=seed
        )

        results = evaluate_classifiers(train_df, test_df)
        for name, acc in results.items():
            results_avg[name] = results_avg.get(name, 0) + acc

    for name, acc in results_avg.items():
        results_avg[name] = acc / N_RODADAS

    print(results_avg)
    print(removed)


if __name__ == "__main__":
    main()
