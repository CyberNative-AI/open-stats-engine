"""estimates clear: the bare form the open-list logs show, and refusals for what they do not settle.

The logs (29 echoes in five open packages) show the command silent, and every later read of results follows a
new fit or a command that sets r(). No log reads e() or r() between the clear and that next command, so both
refuse until something replaces them; stored names are gone, so a name can be stored again by eststo.
"""
import pytest

from test_eststo import mk

from ose.errors import Unsupported


def fitted():
    it, out = mk()
    it.dispatch("regress y x")
    it.dispatch("estimates store m1")
    it.dispatch("eststo m2: quietly regress y z")
    out.seek(0)
    out.truncate()
    return it, out


@pytest.mark.parametrize("form", ["estimates clear", "est clear", "estimates cle", "estimate clear"])
def test_silent_and_drops_every_stored_name(form):
    it, out = fitted()
    it.dispatch(form)
    assert out.getvalue() == ""
    assert it.estimates == {}


@pytest.mark.parametrize("read", ["display e(N)", "display r(N)", "display _b[x]", "eststo",
                                  "estimates store again", "display e(cmd)"])
def test_reading_the_previous_results_refuses(read):
    it, _ = fitted()
    it.dispatch("summarize x")
    it.dispatch("estimates clear")
    with pytest.raises(Unsupported, match="after estimates clear"):
        it.dispatch(read)


def test_a_new_fit_replaces_the_cleared_results_and_names_can_be_reused():
    it, out = fitted()
    it.dispatch("estimates clear")
    it.dispatch("eststo m2: quietly regress y x z")
    assert out.getvalue() == ""
    assert it.e["N"] == 60 and it.estimates["m2"]["df_m"] == 2
    it.dispatch("summarize y")
    assert it.r["N"] == 60
    it.dispatch("regress y x")
    it.dispatch("estimates store m1")
    assert sorted(it.estimates) == ["m1", "m2"]


@pytest.mark.parametrize("form", ["estimates clear m1", "estimates clear, all", "estimates cl"])
def test_other_forms_refuse_without_touching_state(form):
    it, _ = fitted()
    before_e, before_names = it.e, dict(it.estimates)
    with pytest.raises(Unsupported):
        it.dispatch(form)
    assert it.e is before_e and it.estimates == before_names


@pytest.mark.parametrize("command", ["generate w = x + 1", "set mem 500m", "summarize x"])
def test_commands_that_do_not_read_results_still_run_after_the_clear(command):
    # Regression: the marginsplot bookkeeping touched r() before every command.
    it, _ = fitted()
    it.dispatch("estimates clear")
    it.dispatch(command)
