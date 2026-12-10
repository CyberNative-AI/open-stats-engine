"""Stored-model RTF cells are independently checked against estimation results."""
from io import StringIO
import math
import os
import re
import sys

import numpy as np
import pytest
from scipy.stats import norm, t

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'engine'))

from ose import commands  # noqa: F401  Registers interpreter commands.
from ose.dataset import Dataset, Variable
from ose.errors import Unsupported
from ose.interp import Interp
from ose.commands.esttab import _a3


@pytest.fixture
def stored(tmp_path):
    output = StringIO()
    it = Interp(cwd=str(tmp_path), out=output)
    x = np.arange(12, dtype=float)
    z = np.array([0., 1., 1., 0., 1., 0., 0., 1., 0., 1., 0., 1.])
    y = 1.6 * x - 0.4 * z + np.array([0.1, 1., -0.2, 0.3, -1., 0.5, 0.4, -0.6, 0.2, 0.9, -0.8, 0.7])
    it.ds = Dataset([Variable('y', 'double', y), Variable('x', 'double', x, label='Signal'),
                     Variable('z', 'double', z, label='Control')])
    it.dispatch('quietly regress y x z')
    it.dispatch('eststo full')
    it.dispatch('quietly regress y x')
    it.dispatch('eststo lean')
    return it, output


def rtf_rows(path):
    # Decode only the table structure and plain invented strings used by these tests.
    rows = []
    for body in re.findall(r'\\intbl ?(.*?)\\row', path.read_text(), flags=re.S):
        body = re.sub(r'(?:\\pard\\intbl)?\\q[lc] ', '', body)
        cells = re.split(r'\\cell ', body)
        assert cells.pop() == ''
        rows.append([cell.replace(r'\line ', '\n') for cell in cells])
    return rows


def expected_pair(model, name, distribution):
    if name not in model['_colnames']:
        return ''
    column = model['_colnames'].index(name)
    coefficient = model['_b'][column]
    error = math.sqrt(model['V'][column, column])
    probability = 2 * distribution.sf(abs(coefficient / error))
    stars = '*' * sum(probability < cut for cut in (0.10, 0.05, 0.01))
    return f'{coefficient:.2f}{stars}\n({error:.2f})'


def test_rtf_reads_cells_in_eststo_and_order_order(stored, tmp_path):
    it, output = stored
    it.dispatch('esttab using "my table.rtf", b(2) se title("Model results") '
                'mtitles("Full model" "Lean model") label nogap onecell compress unstack '
                'keep(x z) order(z x) star(* 0.10 ** 0.05 *** 0.01) replace legend')
    path = tmp_path / 'my table.rtf'
    assert r'\pard Model results\par' in path.read_text()
    assert r'\trgaph54' in path.read_text()
    full, lean = (it.estimates[name] for name in ('full', 'lean'))
    assert rtf_rows(path) == [
        ['', '(1)', '(2)'], ['', 'Full model', 'Lean model'],
        ['Control', expected_pair(full, 'z', t(full['df_r'])), '\n'],
        ['Signal', expected_pair(full, 'x', t(full['df_r'])), expected_pair(lean, 'x', t(lean['df_r']))],
        ['N', '12', '12'],
    ]
    assert r'\pard\sb120 Standard errors in parentheses\par' in path.read_text()
    assert r'\pard * p < 0.10, ** p < 0.05, *** p < 0.01\par' in path.read_text()
    assert output.getvalue().splitlines()[-2:] == [
        '(file my table.rtf not found)', '(output written to my table.rtf)',
    ]
    it.dispatch('esttab using "my table.rtf", replace b(2) se')
    assert output.getvalue().splitlines()[-2:] == ['(output written to my table.rtf)'] * 2


def test_rtf_explicit_order_footer_and_model_specific_reference(stored, tmp_path):
    it, _ = stored
    full, lean = (it.estimates[name] for name in ('full', 'lean'))
    # Set the ratio to 2.2 so the reference distribution changes the star.
    for model, ll in ((full, -12.3456), (lean, -9.7123)):
        column = model['_colnames'].index('x')
        model['_b'][column] = 2.2 * math.sqrt(model['V'][column, column])
        model['ll'] = ll
    del lean['df_r']
    lean['cmd'] = 'xtpcse'
    it.dispatch('esttab lean full using named.rtf, se b(2) r2 scalars(ll) collabels(none) '
                'keep(x _cons) varlabels(_cons Constant) star(* 0.10 ** 0.05 *** 0.01) nogap')
    lean_b, lean_se = expected_pair(lean, 'x', norm).splitlines()
    full_b, full_se = expected_pair(full, 'x', t(full['df_r'])).splitlines()
    assert lean_b.endswith('**') and full_b.endswith('*') and not full_b.endswith('**')
    rows = rtf_rows(tmp_path / 'named.rtf')
    assert rows[2:5] == [['x', lean_b, full_b], ['', lean_se, full_se],
                         ['Constant', expected_pair(lean, '_cons', norm).splitlines()[0],
                          expected_pair(full, '_cons', t(full['df_r'])).splitlines()[0]]]
    assert rows[-2:] == [['R2', f"{lean['r2']:.3f}", f"{full['r2']:.3f}"], ['ll', '-9.71', '-12.35']]


@pytest.mark.parametrize(('options', 'message'), [
    ('drop(x)', 'drop'), ('indicate(y=x)', 'indicate'), ('stats(N)', 'stats'), ('s(N)', 'option s$'),
    ('addnotes(text)', 'addnotes'), ('append', 'append'), ('nonumbers', 'nonumbers'),
    ('p', 'option p$'), ('t', 'option t$'), ('ci', 'ci'), ('b(3)', r'option b\(3\)'),
    ('se(3)', r'option se\(3\)'), ('se(a4)', r'option se\(a4\)'),
    ('b(%9.0g)', r'b\(%9\.0g\)'), ('se(%4.4f)', r'se\(%4\.4f\)'),
    ('r2(%7.3e)', r'r2\(%7\.3e\)'), ('r2(%2.1f)', r'e\(r2\) does not fit %2\.1f'),
    ('star(+ 0.05 * 0.10)', '0.10 is outside'), ('star(+ nan)', 'nan is outside'),
    ('star(+)', 'requires symbol and threshold pairs'),
    ('keep(unknown)', r'keep\(\).*unknown'), ('order(unknown)', r'order\(\).*unknown'),
    ('mtitles("One")', 'one title per model'),
    ('collabels(yes)', 'collabels'), ('keep(x x)', 'duplicate coefficient names'),
])
def test_rtf_refuses_without_replacing_existing_file(stored, tmp_path, options, message):
    it, _ = stored
    target = tmp_path / 'existing.rtf'
    target.write_bytes(b'previous output')
    with pytest.raises(Unsupported, match=message):
        it.dispatch(f'esttab using existing.rtf, replace b(2) se {options}')
    assert target.read_bytes() == b'previous output'


@pytest.mark.parametrize(('key', 'value', 'message'), [
    ('_eqnames', ['first', 'second'], 'multiple equations'),
    ('_unpinned', {'x': 'unwitnessed coefficient'}, 'results that are not pinned'),
    ('ll', np.inf, r'finite stored e\(ll\)'),
])
def test_rtf_refuses_results_that_cannot_be_read(stored, tmp_path, key, value, message):
    it, _ = stored
    it.estimates['full'][key] = value
    it.estimates['lean']['ll'] = -2.5
    with pytest.raises(Unsupported, match=message):
        it.dispatch('esttab using out.rtf, b(2) se unstack scalars(ll)')
    assert not (tmp_path / 'out.rtf').exists()


def test_rtf_default_a3_for_coefficients_errors_and_ll(stored, tmp_path):
    it, _ = stored
    it.dispatch('esttab using plain.rtf, se onecell nogap scalars(ll)')
    it.dispatch('esttab using ignored-t.rtf, se t(3) onecell nogap scalars(ll)')
    path = tmp_path / 'plain.rtf'
    assert path.read_bytes() == (tmp_path / 'ignored-t.rtf').read_bytes()
    rows = {row[0]: row[1:] for row in rtf_rows(path)[2:]}
    for index, model in enumerate(it.estimates.values()):
        for column, name in enumerate(model['_colnames']):
            b = model['_b'][column]
            se = math.sqrt(model['V'][column, column])
            p = 2 * t(model['df_r']).sf(abs(b / se))
            stars = '*' * sum(p < cut for cut in (0.05, 0.01, 0.001))
            assert rows[name][index] == f'{independent_a3(b)}{stars}\n({independent_a3(se)})'
        assert rows['ll'][index] == independent_a3(model['ll'])
    assert rows['z'][0].startswith('-') and rows['z'][1] == '\n'


@pytest.mark.parametrize('ll', [-10000, 10000, 0.0009, 1.0625])
def test_rtf_default_a3_refuses_unwitnessed_ll_formats(stored, tmp_path, ll):
    it, _ = stored
    it.estimates['full']['ll'] = ll
    path = tmp_path / 'existing.rtf'
    path.write_bytes(b'prior table')
    with pytest.raises(Unsupported, match=r'a3 for e\(ll\)'):
        it.dispatch('esttab using existing.rtf, replace se scalars(ll)')
    assert path.read_bytes() == b'prior table'


def test_rtf_unpinned_ll_refuses_only_a_requested_ll(stored, tmp_path):
    it, _ = stored
    it.dispatch('quietly regress y x [pw=x], robust')
    it.dispatch('eststo weighted')
    it.dispatch('esttab full weighted using pinned.rtf, se t(3) scalars(ll)')   # pweight e(ll) is stored
    assert (tmp_path / 'pinned.rtf').is_file()
    # A model whose e(ll) is unpinned (as after analytic weights with clusters) refuses only when asked.
    del it.estimates['weighted']['ll']
    it.estimates['weighted']['_unpinned'] = {'ll': 'weighted regress log likelihood'}
    it.dispatch('esttab full weighted using plain.rtf, b(2) se t(3)')
    assert (tmp_path / 'plain.rtf').is_file()
    with pytest.raises(Unsupported, match=r'model weighted: e\(ll\).*weighted regress log likelihood'):
        it.dispatch('esttab full weighted using with-ll.rtf, se t(3) scalars(ll)')
    assert not (tmp_path / 'with-ll.rtf').exists()


def test_rtf_base_and_omitted_levels_read_as_zero_with_no_standard_error(tmp_path):
    # A base level used to print an empty cell and an omitted level "(0.00)",
    # a standard error nobody estimated. Both now read as the CSV/TeX rows do: 0 with (.).
    it = Interp(cwd=str(tmp_path), out=StringIO())
    rng = np.random.default_rng(1)
    n = 48
    x = rng.normal(size=n)
    g = np.array([1., 2., 3.] * 16)
    f = np.repeat([1., 2., 3., 4.], 12)
    h = np.tile([1., 2., 3., 4., 5., 6.], 8)  # determines g, so 2.g and 3.g are omitted
    it.ds = Dataset([Variable('y', 'double', x * 1.3 + g + rng.normal(size=n)), Variable('x', 'double', x),
                     Variable('g', 'double', g), Variable('f', 'double', f), Variable('h', 'double', h)])
    it.dispatch('quietly reghdfe y x i.g, absorb(f h) cluster(f)')
    it.dispatch('eststo m1')
    model = it.estimates['m1']
    assert '1.g' in model['_fullnames'] and '1.g' not in model['_colnames']
    it.dispatch('esttab m1 using levels.rtf, b(2) se onecell nogap replace')
    rows = {row[0]: row[1] for row in rtf_rows(tmp_path / 'levels.rtf')[2:-1]}
    assert rows['1.g'] == rows['2.g'] == rows['3.g'] == '0.00\n(.)'
    assert rows['x'] == expected_pair(model, 'x', t(model['df_r']))


@pytest.mark.parametrize(('value', 'text'), [
    # The four worked examples in the published a3 rule, then integers and the three-decimal floor.
    (0.00123456, '0.00123'), (1.23456, '1.235'), (12.3456, '12.35'), (1234.56, '1234.6'),
    (2.0, '2'), (0.5, '0.500'), (0.0429371, '0.0429'), (99.994, '99.99'), (9876.54, '9876.5'),
    (-0.0429371, '-0.0429'),
])
def test_a3_follows_the_published_rule(value, text):
    assert _a3(value, 'x') == text


@pytest.mark.parametrize(('value', 'message'), [
    (0.000999, 'outside the range'), (10000.5, 'outside the range'), (23456.0, 'outside the range'),
    (0.99996, 'next power of ten'), (9.99996, 'next power of ten'), (0.0999997, 'next power of ten'),
    (1.0625, 'tie'),
])
def test_a3_refuses_what_the_rule_leaves_open(value, message):
    with pytest.raises(Unsupported, match=message):
        _a3(value, 'x')


def independent_a3(value):
    # Decimal places from the stated rule via log10 and %-formatting, not the engine's Decimal path.
    size = abs(value)
    places = 2 - math.floor(math.log10(size)) if size < 1 else max(1, 4 - len(str(int(size))))
    return '%.*f' % (places, value)


def test_rtf_se_a_cells_use_the_published_a3_rule(stored, tmp_path):
    # UYWSDC do l.118 form: b(2) se(a) over the eststo list.
    it, output = stored
    it.dispatch('esttab using auto.rtf, b(2) se(a) label nogap onecell star(* 0.10 ** 0.05 *** 0.01) replace')
    full, lean = (it.estimates[name] for name in ('full', 'lean'))
    rows = {row[0]: row[1:] for row in rtf_rows(tmp_path / 'auto.rtf')[2:-1]}
    for label, name in (('Signal', 'x'), ('Control', 'z'), ('Constant', '_cons')):
        for model, cell in zip((full, lean), rows[label]):
            if name not in model['_colnames']:
                assert cell == '\n'
                continue
            column = model['_colnames'].index(name)
            coefficient, error = model['_b'][column], math.sqrt(model['V'][column, column])
            assert cell.splitlines()[0].startswith(f'{coefficient:.2f}')
            assert cell.splitlines()[1] == f'({independent_a3(error)})'
    assert output.getvalue().splitlines()[-1] == '(output written to auto.rtf)'


def test_rtf_r2_is_an_empty_cell_only_for_a_pseudo_r2_model(stored, tmp_path):
    # estout help, stats(): a statistic missing for a model leaves an empty results cell.
    it, _ = stored
    it.dispatch('quietly logit z x')
    it.dispatch('eststo binary')
    assert 'r2' not in it.estimates['binary'] and np.isfinite(it.estimates['binary']['r2_p'])
    it.dispatch('esttab full binary using mixed.rtf, se r2 onecell scalars(ll)')
    rows = {row[0]: row[1:] for row in rtf_rows(tmp_path / 'mixed.rtf')[2:]}
    assert rows['R2'] == [f"{it.estimates['full']['r2']:.3f}", '']
    assert rows['ll'][1] == independent_a3(it.estimates['binary']['ll'])
    # A model with neither R-squared still refuses: the engine may just not store it.
    del it.estimates['lean']['r2']
    with pytest.raises(Unsupported, match='r2 unavailable for a stored model'):
        it.dispatch('esttab full lean using lean.rtf, se r2')
    assert not (tmp_path / 'lean.rtf').exists()


def test_rtf_fixed_export_checks_every_cell_against_stored_results(stored, tmp_path):
    it, output = stored
    it.ds.var('y').label = 'Measured response'
    full, lean = (it.estimates[name] for name in ('full', 'lean'))

    # Give the synthetic models controlled two-sided p-values on both sides of the display cuts.
    # Keep the covariance from each fit and use it to construct the invented coefficients.
    for model, probabilities in ((full, {'x': .032, 'z': .076, '_cons': .19}),
                                 (lean, {'x': .004, '_cons': .042})):
        for name, probability in probabilities.items():
            j = model['_colnames'].index(name)
            model['_b'][j] = -t.isf(probability / 2, model['df_r']) * math.sqrt(model['V'][j, j])

    it.dispatch('esttab lean full using measured.rtf, order(z x) b(%8.2f) se(%8.2f) '
                'obs r2(%8.2f) star(+ 0.10 * 0.05 ** 0.01) replace label onecell')
    path = tmp_path / 'measured.rtf'

    def pair(model, name):
        if name not in model['_colnames']:
            return '\n'
        j = model['_colnames'].index(name)
        coefficient, error = model['_b'][j], math.sqrt(model['V'][j, j])
        probability = 2 * t.sf(abs(coefficient / error), model['df_r'])
        band = sum(probability < threshold for threshold in (.10, .05, .01))
        return '%.2f%s\n(%.2f)' % (coefficient, ('', '+', '*', '**')[band], error)

    rows = rtf_rows(path)
    assert rows == [
        ['', '(1)', '(2)'], ['', 'Measured response', 'Measured response'],
        ['Control', pair(lean, 'z'), pair(full, 'z')], ['', '', ''],
        ['Signal', pair(lean, 'x'), pair(full, 'x')], ['', '', ''],
        ['Constant', pair(lean, '_cons'), pair(full, '_cons')],
        ['Observations', '%d' % lean['N'], '%d' % full['N']],
        ['R2', '%.2f' % lean['r2'], '%.2f' % full['r2']],
    ]
    assert [cell.splitlines()[0][-1:] for cell in [rows[2][2], rows[4][2]]] == ['+', '*']
    assert rows[4][1].splitlines()[0].endswith('**')
    assert r'\pard + p < 0.10, * p < 0.05, ** p < 0.01\par' in path.read_text()
    assert output.getvalue().splitlines()[-1] == '(output written to measured.rtf)'


def test_rtf_number_formats_share_the_same_layout(stored, tmp_path):
    it, _ = stored
    it.ds.var('y').label = 'Measured response'
    options = 'label onecell obs'
    it.dispatch(f'esttab using auto.rtf, {options} b(2) se(a) r2 legend')
    it.dispatch(f'esttab using fixed.rtf, {options} b(%8.2f) se(%8.2f) r2(%8.2f)')
    auto, fixed = (tmp_path / name for name in ('auto.rtf', 'fixed.rtf'))

    def layout(rows):
        return rows[:2] + [
            [label, *(re.sub(r'-?\d+(?:\.\d+)?', '#', cell) for cell in cells)]
            for label, *cells in rows[2:]
        ]

    auto_rows, fixed_rows = rtf_rows(auto), rtf_rows(fixed)
    assert layout(auto_rows) == layout(fixed_rows)
    assert auto_rows != fixed_rows
    auto_notes, fixed_notes = (path.read_text().rsplit(r'\row', 1)[1] for path in (auto, fixed))
    assert auto_notes == fixed_notes
    assert r'\pard * p < 0.05, ** p < 0.01, *** p < 0.001\par' in auto_notes


def test_rtf_fixed_formats_use_independent_precision_and_bare_se_inherits_b(stored, tmp_path):
    it, _ = stored
    it.dispatch('esttab full using formats.rtf, b(%9.4f) se r2(%8.3f) onecell nogap')
    model = it.estimates['full']
    j = model['_colnames'].index('x')
    rows = {row[0]: row[1] for row in rtf_rows(tmp_path / 'formats.rtf')[2:]}
    coefficient, error = model['_b'][j], math.sqrt(model['V'][j, j])
    assert rows['x'].splitlines() == ['%.4f***' % coefficient, '(%.4f)' % error]
    assert rows['R2'] == '%.3f' % model['r2']


def row_borders(path):
    # Per table row: the distinct cell borders it declares, in the order written.
    rows = re.findall(r'\\trowd(.*?)\\row', path.read_text(), flags=re.S)
    return [list(dict.fromkeys(re.findall(r'\\clbrdr([tb])\\brdrs\\brdrw(\d+)', row))) for row in rows]


@pytest.mark.parametrize('layout', ['onecell', 'nogap', ''])
def test_rtf_rules_the_boundary_between_coefficients_and_statistics(stored, tmp_path, layout):
    # The export draws a 0.5 pt rule between the last coefficient row and the first
    # statistics row, on both sides, so a page break at that boundary keeps it on each page.
    it, _ = stored
    it.dispatch(f'esttab full lean using ruled.rtf, b(2) se label obs r2 {layout} replace')
    borders = row_borders(tmp_path / 'ruled.rtf')
    stats_from = next(i for i, row in enumerate(rtf_rows(tmp_path / 'ruled.rtf')) if row[0] == 'Observations')
    assert borders[0] == [('t', '20')]
    assert borders[1] == [('b', '10')]
    assert borders[stats_from - 1] == [('b', '10')]
    assert borders[stats_from] == [('t', '10')]
    assert borders[-1] == [('b', '20')]
    assert all(not row for i, row in enumerate(borders) if i not in {0, 1, stats_from - 1, stats_from, len(borders) - 1})
