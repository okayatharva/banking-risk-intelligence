import core


def test_pipeline():
    df = core.clean(core.synthetic(300))
    res = core.train(df)
    assert res["best"] in res["models"]
    assert len(res["pd"]) == len(df) and ((res["pd"] >= 0) & (res["pd"] <= 1)).all()
    assert res["metrics"].roc_auc.between(0, 1).all()
    assert not set(core.SENSITIVE) & set(core.FEATURES)
    assert len(core.explain(res["models"][res["best"]], df.iloc[[0]], df)) == len(core.FEATURES)


def test_risk_maths():
    assert core.expected_loss(0.5, 1000, 0.4) == 200
    assert list(core.category(__import__("numpy").array([0.1, 0.3, 0.9]))) == ["Low", "Medium", "High"]
