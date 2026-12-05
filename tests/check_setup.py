import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from judge.client import LlamaServer, judge, server_version
from judge.config import experiment, llama_bin, llama_cpp_cfg, models
from judge.data import load_pairs
from judge.prompts import build_messages


def find_problems(exp_name):
    exp = experiment(exp_name)
    all_models = models()
    problems = []

    server = llama_bin("llama-server")
    if not Path(server).exists() and shutil.which(server) is None:
        problems.append(f"brak llama-server: {server} (sprawdź LLAMA_CPP_DIR w .env)")
    else:
        version = server_version()
        build = str(llama_cpp_cfg()["build"])
        if build not in version:
            problems.append(f"inny build llama.cpp: {version}, a w configs/models.yaml: {build}")

    for ds in exp["datasets"]:
        try:
            pairs = load_pairs(ds)
        except FileNotFoundError:
            problems.append(f"brak danych {ds} (uruchom: python main.py data)")
            continue
        if len(pairs) == 0:
            problems.append(f"pusty zbiór {ds}")

    for m in exp["models"]:
        if m not in all_models:
            problems.append(f"model {m} nie jest opisany w configs/models.yaml")
            continue
        for q in exp["quants"]:
            path = all_models[m].gguf_path(q)
            if not path.exists():
                problems.append(f"brak modelu {path.relative_to(ROOT)}")
    return problems


def one_real_call(exp_name):
    exp = experiment(exp_name)
    model = models()[exp["models"][0]]
    quant = exp["quants"][0]
    ds = exp["datasets"][-1]
    pair = load_pairs(ds, 1)[0]
    if exp["prompt_lang"] == "auto":
        lang = pair["lang"]
    else:
        lang = exp["prompt_lang"]
    messages = build_messages(pair, "12", lang, model.assistant_prefill)
    with LlamaServer(model, quant) as server:
        verdict = judge(server.url, messages, model, temperature=0.0, seed=0, top_logprobs=10)
    print(f"{model.key} {quant} na {pair['pair_id']}: wybrał {verdict.slot}, masa A+B {verdict.format_mass}")
    assert verdict.error is None
    assert verdict.slot in ["A", "B"]


def check(exp_name):
    problems = find_problems(exp_name)
    if len(problems) > 0:
        print(f"{exp_name.upper()} nie jest gotowe:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    if "--run" in sys.argv:
        one_real_call(exp_name)
    print(f"{exp_name.upper()} gotowe do uruchomienia")