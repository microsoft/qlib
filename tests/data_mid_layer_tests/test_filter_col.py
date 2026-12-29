# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pandas as pd

from qlib.data.dataset.processor import FilterCol


def test_filter_col_preserves_same_named_labels():
    columns = pd.MultiIndex.from_tuples([("feature", "ret"), ("label", "ret"), ("feature", "vol"), ("feature", "open")])
    frame = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=columns)
    result = FilterCol(fields_group="feature", col_list=["open", "vol"])(frame)
    pd.testing.assert_frame_equal(result, frame.iloc[:, 1:])


def test_filter_col_does_not_learn_names_from_other_groups():
    processor = FilterCol(fields_group="feature", col_list=["vol"])
    first = pd.DataFrame([[1.0, 2.0]], columns=pd.MultiIndex.from_tuples([("feature", "vol"), ("label", "ret")]))
    second = pd.DataFrame([[3.0, 4.0]], columns=pd.MultiIndex.from_tuples([("feature", "vol"), ("feature", "ret")]))
    pd.testing.assert_frame_equal(processor(first), first)
    pd.testing.assert_frame_equal(processor(second), second.iloc[:, :1])


def test_filter_col_accepts_a_single_column_name():
    columns = pd.MultiIndex.from_tuples([("feature", "v"), ("feature", "vol"), ("label", "ret")])
    frame = pd.DataFrame([[1.0, 2.0, 3.0]], columns=columns)
    result = FilterCol(fields_group="feature", col_list="vol")(frame)
    pd.testing.assert_frame_equal(result, frame.iloc[:, [1, 2]])
