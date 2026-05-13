import argparse

from .formalize import formalize_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Formalize a single_turn_<model>.jsonl into final_qa_5region_vn.csv"
    )
    parser.add_argument(
        "--data_path",
        required=True,
        help="Path to the source JSONL file, e.g. data/single_turn_sonnet4_6.jsonl",
    )
    parser.add_argument(
        "--csv_path",
        default=None,
        help=(
            "Destination CSV path (default: same directory as data_path, "
            "file name 'final_qa_5region_vn.csv')"
        ),
    )
    args = parser.parse_args()
    formalize_jsonl(args.data_path, args.csv_path)


if __name__ == "__main__":
    main()
