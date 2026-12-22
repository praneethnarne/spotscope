import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_committed_onnx_results_match_pytorch():
    d = json.loads((ROOT / "results" / "eval" / "onnx_export.json").read_text())
    for r in d["runs"]:
        assert r["max_abs_logit_diff"] < 1e-3
        assert r["argmax_agrees_on_all"]
