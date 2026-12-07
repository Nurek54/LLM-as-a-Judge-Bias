"""Skróty do skryptów:

  python main.py data          -> scripts/prepare_data.py
  python main.py models list   -> scripts/models.py list
  python main.py run p1 ...    -> scripts/run.py p1 ...
  python main.py analyze p1    -> scripts/analyze.py p1
  python main.py download      -> scripts/experiments/rq1_position_bias/download_models.py
  python main.py translate     -> scripts/experiments/rq3_language_family/translate_llmbar.py
  python main.py report p1     -> scripts/experiments/rq1_position_bias/report_p1.py
  python main.py report p2     -> scripts/experiments/rq2_quantization/report_p2.py
  python main.py report p3     -> scripts/experiments/rq3_language_family/report_p3.py
"""
import runpy
import sys
from pathlib import Path

SCRIPTS = {
    "data": "prepare_data.py",
    "models": "models.py",
    "run": "run.py",
    "analyze": "analyze.py",
    "download": "experiments/rq1_position_bias/download_models.py",
    "translate": "experiments/rq3_language_family/translate_llmbar.py",
}
REPORTS = {
    "p1": "experiments/rq1_position_bias/report_p1.py",
    "p2": "experiments/rq2_quantization/report_p2.py",
    "p3": "experiments/rq3_language_family/report_p3.py",
}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    command = sys.argv[1]
    args = sys.argv[2:]
    if command == "report" and len(args) > 0 and args[0] in REPORTS:
        name = REPORTS[args[0]]
        args = args[1:]
    elif command in SCRIPTS:
        name = SCRIPTS[command]
    else:
        print(__doc__)
        sys.exit(1)
    script = Path(__file__).parent / "scripts" / name
    sys.argv = [str(script)] + args
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
