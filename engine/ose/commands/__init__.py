from functools import partial

from ..interp import command
from . import core, data, summ, control, byprefix, macrofns, graph, shape, estimation, regress, logit, tab, combine, esttab, egen, means  # noqa: F401  (registers commands)
from . import inspect_data  # noqa: F401  (registers commands)
from . import psmatch2, teffects  # noqa: F401  (registers commands)
from . import pstest  # noqa: F401  (registers commands)
from . import tsset  # noqa: F401
from . import eststo  # noqa: F401
from . import estout  # noqa: F401
from . import importdelim  # noqa: F401
from . import ttest, esize  # noqa: F401
from . import margins  # noqa: F401
from . import xlincom  # noqa: F401
from . import asdoc  # noqa: F401
from . import destring  # noqa: F401
from . import post  # noqa: F401
from . import frames  # noqa: F401
from . import recode  # noqa: F401
from . import xtpoisson  # noqa: F401
from . import estpost  # noqa: F401
from . import levelsof  # noqa: F401
from . import putexcel  # noqa: F401
from . import fmtconfirm  # noqa: F401
from . import matrix  # noqa: F401
from . import program  # noqa: F401
from . import twoway  # noqa: F401
from . import eclplot  # noqa: F401
from . import table  # noqa: F401
from . import coefplot  # noqa: F401
from . import xtreg  # noqa: F401
from . import areg  # noqa: F401
from . import conditional_logit  # noqa: F401
from . import input, listing  # noqa: F401
from . import tabout  # noqa: F401
from . import center  # noqa: F401
from . import conley  # noqa: F401
from . import mmerge, survwgt  # noqa: F401
from . import xtpcse  # noqa: F401
from . import ivregress, estat_iv  # noqa: F401
from . import predict  # noqa: F401
from . import test  # noqa: F401
from . import genl  # noqa: F401
from . import xtscc  # noqa: F401
from . import duplicates  # noqa: F401
from . import rwolf2  # noqa: F401
from . import conjoint  # noqa: F401
from . import tabi  # noqa: F401
from . import ranksum  # noqa: F401
from . import ppmlhdfe, marginsplot  # noqa: F401
from . import mlogit  # noqa: F401
from . import predictnl  # noqa: F401
from . import frmttable  # noqa: F401
from . import outreg  # noqa: F401
from . import vioplot  # noqa: F401
from . import parmest  # noqa: F401
from . import mcci  # noqa: F401
from . import clus_nway  # noqa: F401
from . import catplot  # noqa: F401
from . import grc1leg2  # noqa: F401
from . import outreg2  # noqa: F401
from . import reg3  # noqa: F401

# Attach the drawing style when a twoway command creates its graph. The plot
# builder and layout keep ownership of the data and axis geometry.
command("twoway", 2)(graph.draw_twoway)
command("line", 4)(partial(graph.draw_twoway, plot="line"))
command("scatter", 7)(partial(graph.draw_twoway, plot="scatter"))


@command("estimates", 3)
def _estimates(it, rest):
    words = rest.split()
    if len(words) == 2 and len(words[0]) >= 3 and "restore".startswith(words[0]):
        result = it.estimates.get(words[1])
        if result is not None and result.get("cmd") == "teffects":
            it.e = dict(result)
            return
    return estimation.cmd_estimates(it, rest)
