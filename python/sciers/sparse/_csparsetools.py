# ruff: noqa: UP031  -- as in SciPy's module, which this follows
"""SciPy's ``_csparsetools`` for LIL matrices, whose rows are sorted Python lists."""

from bisect import bisect_left, bisect_right


def _find(M, N, rows, datas, i, j):
    """The row, its data, the column and the column's place in them."""
    if i < -M or i >= M:
        raise IndexError("row index (%d) out of bounds" % (i,))
    if i < 0:
        i += M
    if j < -N or j >= N:
        raise IndexError("column index (%d) out of bounds" % (j,))
    if j < 0:
        j += N
    row = rows[i]
    return row, datas[i], int(j), bisect_left(row, j)


def lil_get1(M, N, rows, datas, i, j):
    row, data, j, pos = _find(M, N, rows, datas, i, j)
    return data[pos] if pos != len(row) and row[pos] == j else 0


def lil_insert(M, N, rows, datas, i, j, x):
    """Stores ``x`` at ``(i, j)``; a zero removes the entry."""
    row, data, j, pos = _find(M, N, rows, datas, i, j)
    found = pos < len(row) and row[pos] == j
    if x == 0:
        if found:
            del row[pos]
            del data[pos]
    elif found:
        data[pos] = x
    else:
        row.insert(pos, j)
        data.insert(pos, x)


def lil_get_lengths(rows, output):
    output[:] = [len(row) for row in rows]


def lil_flatten_to_array(rows, output):
    output[:] = [v for row in rows for v in row]


def lil_fancy_get(M, N, rows, datas, new_rows, new_datas, i_idx, j_idx):
    for x, (i_row, j_row) in enumerate(zip(i_idx.tolist(), j_idx.tolist())):
        new_row, new_data = [], []
        for y, (i, j) in enumerate(zip(i_row, j_row)):
            row, data, j, pos = _find(M, N, rows, datas, i, j)
            if pos != len(row) and row[pos] == j:
                new_row.append(y)
                new_data.append(data[pos])
        new_rows[x] = new_row
        new_datas[x] = new_data


def lil_fancy_set(M, N, rows, datas, i_idx, j_idx, values):
    assert i_idx.shape == j_idx.shape
    for i_row, j_row, v_row in zip(i_idx.tolist(), j_idx.tolist(), values):
        for i, j, v in zip(i_row, j_row, v_row):
            lil_insert(M, N, rows, datas, i, j, v)


def lil_get_row_ranges(M, N, rows, datas, new_rows, new_datas, irows, j_start, j_stop, j_stride, nj):
    """The columns ``range(j_start, j_stop, j_stride)``, ``nj`` of them, of the rows ``irows``."""
    if j_stride == 0:
        raise ValueError("cannot index with zero stride")
    for nk, k in enumerate(irows):
        if k >= M or k < -M:
            raise ValueError("row index %d out of bounds" % (k,))
        row, data = rows[k], datas[k]
        if j_stride == 1 and nj == N:
            new_rows[nk], new_datas[nk] = list(row), list(data)
            continue
        if j_stride > 0:
            places = range(bisect_left(row, j_start), bisect_left(row, j_stop))
        else:
            places = range(bisect_right(row, j_start) - 1, bisect_right(row, j_stop) - 1, -1)
        for m in places:
            p, r = divmod(int(row[m]) - j_start, j_stride)
            if not r:
                new_rows[nk].append(p)
                new_datas[nk].append(data[m])
