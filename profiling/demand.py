
import json
from pathlib import Path

COLOCATION_DIR = Path(__file__).resolve().parent / "colocation"
DEFAULT_COEFFICIENTS = COLOCATION_DIR / "coefficients.json"


def coeff_key(model: str, seq_len=0, output_len=0) -> str:
    s = int(seq_len) if seq_len else 0
    o = int(output_len) if output_len else 0
    return f"{model}|s{s}|o{o}"


def q_from_coeffs(coeffs: dict, batch: int) -> float:
    return coeffs["q_alpha"] * batch + coeffs["q_beta"]


def f_from_coeffs(coeffs: dict, batch: int) -> float:
    return coeffs["f1"] * batch


def demand_from_coeffs(coeffs: dict, batch: int) -> dict:
    return {"bytes": q_from_coeffs(coeffs, batch), "flops": f_from_coeffs(coeffs, batch)}


class CoefficientTable:
    def __init__(self, path: str | Path = DEFAULT_COEFFICIENTS):
        self.path = Path(path)
        self.coeffs = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, model, batch, seq_len, output_len):
        coeffs = self.coeffs.get(coeff_key(model, seq_len, output_len))
        if coeffs is None:
            return None
        return demand_from_coeffs(coeffs, int(batch))
