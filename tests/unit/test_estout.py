"""Invented inputs for the screen layout and shared option syntax."""
import numpy as np
import pytest

from test_eststo import mk

from ose.dataset import Dataset, Variable
from ose.errors import StataError, Unsupported
from ose.syntax import parse_options


TABLE = ('estout, label title(Example table) varlabels(_cons "Intercept") '
         'cells(b(fmt(%9.3f) star) se(fmt(2) par)) '
         'stats(N ll aic bic, label(Sample "Log likelihood" AIC BIC)) '
         'starlevels(* 0.10 ** 0.05 *** 0.01)')


def model(it, columns, b, se, n, ll, title):
    return {"cmd": "logit", "depvar": "purchase", "_colnames": columns,
            "_b": np.array(b), "V": np.diag(np.square(se)), "N": n, "ll": ll,
            "rank": len(columns), "_eststo_title": title, "_sample_ds": it.ds}


def table_session():
    it, out = mk()
    it.ds.var("x").label = "Income bracket before baseline"
    it.ds.var("z").label = "Age"
    it.eststo_names = ["est1", "second"]
    it.estimates = {
        "est1": model(it, ["x", "_cons"], [0.35, -0.4], [0.1, 0.2], 60, -12, "Sample A"),
        "second": model(it, ["x", "z", "_cons"], [0.15, -0.33, 0.0], [0.1, 0.2, 0.1], 48, -10, "Sample B"),
    }
    it.estimates["other"] = dict(it.estimates["est1"], _eststo_title="Manual store")
    return it, out


def test_out_layout_and_inference():
    it, out = table_session()
    it.dispatch(TABLE)
    lines = out.getvalue().splitlines()
    rule = "-" * 52
    assert lines == [
        "", "Example table", rule,
        "                         Sample A        Sample B   ",
        "                             b/se            b/se   ",
        rule,
        "purchase                                            ",
        "Income bracket bef~e        0.350***        0.150   ",
        "                           (0.10)          (0.10)   ",
        "Age                                        -0.330*  ",
        "                                           (0.20)   ",
        "Intercept                  -0.400**         0.000   ",
        "                           (0.20)          (0.10)   ",
        rule,
        "Sample                     60.000          48.000   ",
        "Log likelihood            -12.000         -10.000   ",
        "AIC                        28.000          26.000   ",
        "BIC                        32.189          31.614   ",
        rule,
    ]
    assert "aic" not in it.estimates["est1"] and "bic" not in it.estimates["second"]


@pytest.mark.parametrize("first_equation,stub", [("", "main"), ("y", "y")])
def test_out_combines_within_and_conditional_fits(first_equation, stub):
    it, out = mk()
    it.eststo_names = ["P7", "P8"]
    it.estimates = {
        "P7": dict(model(it, ["x1", "x2", "_cons"], [0.25, -0.0004, 1.5], [0.1, 0.0002, 0.75],
                         12, -3.25, "Model P7"), cmd="xtreg", model="fe", depvar="y", df_r=4,
                   _first_eq=first_equation),
        "P8": dict(model(it, ["x3", "x1"], [2., 0.8], [0.5, 0.4], 6, -2., "Model P8"),
                   cmd="xtlogit", model="fe", depvar="y"),
    }
    it.dispatch('estout, title(Invented pair) label varlabels(_cons Constant) '
                'cells(b(star fmt(%9.3f)) se(par fmt(2))) '
                'stats(N ll aic bic, label(Rows Loglik AIC BIC)) '
                'starlevels(* 0.10 ** 0.05 *** 0.01)')
    rule = "-" * 52
    assert out.getvalue().splitlines() == [
        "", "Invented pair", rule,
        "                         Model P7        Model P8   ",
        "                             b/se            b/se   ",
        rule,
        stub.ljust(52),
        "x1                          0.250*          0.800** ",
        "                           (0.10)          (0.40)   ",
        "x2                         -0.000                   ",
        "                           (0.00)                   ",
        "x3                                          2.000***",
        "                                           (0.50)   ",
        "Constant                    1.500                   ",
        "                           (0.75)                   ",
        rule,
        "Rows                       12.000           6.000   ",
        "Loglik                     -3.250          -2.000   ",
        "AIC                        12.500           8.000   ",
        "BIC                        13.955           7.584   ",
        rule,
    ]


def test_out_limits_the_source_variable_label_before_abbreviation():
    it, out = table_session()
    it.ds.var("x").label = "abcdefghijklmnopqrstuvwxyz0123456789"
    it.dispatch(TABLE)
    assert out.getvalue().splitlines()[7][:20] == "abcdefghijklmnopqr~5"


@pytest.mark.parametrize("change", [
    lambda s: s + " append",
    lambda s: s.replace("estout,", "estout using result.txt,"),
    lambda s: s.replace("fmt(2)", "fmt(3)"),
    lambda s: s.replace(" label ", " label(yes) "),
    lambda s: s.replace("AIC BIC))", "AIC))"),
    lambda s: s.replace("0.10", "0.20"),
])
def test_out_refuses_unwitnessed_options_without_output(change):
    it, out = table_session()
    with pytest.raises(Unsupported):
        it.dispatch(change(TABLE))
    assert out.getvalue() == ""


@pytest.mark.parametrize(("key", "value"), [
    ("_eststo_title", ""),
    ("depvar", "another"),
    ("ll", float("nan")),
    ("rank", 0),
    ("N", 0),
])
def test_out_refuses_incomplete_or_mixed_models_before_printing(key, value):
    it, out = table_session()
    it.estimates["second"][key] = value
    with pytest.raises(Unsupported):
        it.dispatch(TABLE)
    assert out.getvalue() == ""


def test_cluster_space_preserves_the_fit_and_table():
    rng = np.random.default_rng(24)
    x = rng.normal(size=60)
    y = (x + rng.normal(size=60) > 0).astype(float)
    group = np.repeat(np.arange(10, dtype=float), 6)
    it, out = mk()
    it.ds = Dataset([Variable(name, "double", values)
                     for name, values in (("purchase", y), ("x", x), ("group", group))])
    for option in ("cluster(group)", "cluster (group)"):
        it.dispatch(f'eststo, title("Sample A"): quietly logit purchase x, {option}')
    a, b = it.estimates.values()
    np.testing.assert_array_equal(a["_b"], b["_b"])
    np.testing.assert_array_equal(a["V"], b["V"])
    it.dispatch(TABLE)
    assert "Sample A        Sample A" in out.getvalue()


def test_spacing_at_option_boundaries_only():
    assert parse_options('robust cluster \t(group) inflate (x) title("see (left)")') == {
        "robust": True, "cluster": "group", "inflate": "x", "title": '"see (left)"',
    }
    with pytest.raises(StataError, match="option"):
        parse_options("(group) cluster")
    with pytest.raises(StataError, match="unmatched bracket"):
        parse_options("cluster (group")
