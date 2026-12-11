"""Run all five stages without DVC: python solution.py."""
from pipeline import main

if __name__ == "__main__":
    main(default_stage="all")
