"""
python tests/check_quantization.py
python tests/check_quantization.py --run   # jedna prawdziwa ocena modelu
"""

from check_setup import check

if __name__ == "__main__":
    check("p2")