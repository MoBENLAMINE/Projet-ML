"""Lancer :  python -m pytest -q"""
from src.synthetic import synthetique


def test_synthetique_forme_et_vrais_quantiles():
    df = synthetique("synth_bornee", n=500)
    assert len(df) == 500
    assert {"y", "A", "U", "K", "vrai_q05", "vrai_q95"} <= set(df.columns)
    assert df.y.between(1, 14).all()
    assert (df.vrai_q05 <= df.vrai_q95).all()
