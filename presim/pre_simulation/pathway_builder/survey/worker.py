"""Module entry point for a detached survey coordinator."""
import argparse
from .runner import run_worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    run_worker(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
