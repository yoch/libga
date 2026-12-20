"""Compare realistic BO/CBO rows using the same pairing rules as the hard suite."""
import sys

from hard_cmp import compare

if __name__ == "__main__":
    compare(sys.argv[1:], realistic=True)
