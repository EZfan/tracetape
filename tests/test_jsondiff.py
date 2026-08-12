from tracetape.jsondiff import diff_values, equal


def test_equal_returns_no_deltas():
    assert equal({"a": 1}, {"a": 1}) is True
    assert diff_values([1, 2], [1, 2]) == []


def test_scalar_change_path():
    d = diff_values({"a": 1}, {"a": 2})
    assert len(d) == 1
    assert d[0].path == "a" and d[0].op == "change" and (d[0].old, d[0].new) == (1, 2)


def test_nested_dotted_path():
    d = diff_values({"input": {"path": "a.py"}}, {"input": {"path": "b.py"}})
    assert d[0].path == "input.path"


def test_add_and_remove():
    add = diff_values({"a": 1}, {"a": 1, "b": 2})
    assert add[0].op == "add" and add[0].path == "b"
    rem = diff_values({"a": 1, "b": 2}, {"a": 1})
    assert rem[0].op == "remove" and rem[0].path == "b"


def test_list_index_diff():
    d = diff_values([1, 2, 3], [1, 9, 3])
    assert d[0].path == "1" and d[0].new == 9


def test_list_length_change():
    d = diff_values([1, 2], [1, 2, 3])
    assert any(x.op == "add" and x.path == "2" for x in d)
