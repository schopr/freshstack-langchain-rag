import numpy as np
import pytest

from fsrag.windows import doc_scores, make_windows, rerank


def test_windows_overlap_and_cover():
    body = list(range(1000))
    w = make_windows([-1], body, size=512, overlap=64, eos=-2)
    assert all(x[0] == -1 and x[-1] == -2 and len(x) <= 514 for x in w)
    assert w[1][1] == 512 - 64            # second window starts 448 tokens in
    assert w[-1][-2] == 999                # last window reaches the end
    assert w[0][1 + 512 - 64:1 + 512] == w[1][1:1 + 64]  # the 64-token overlap


def test_short_and_empty_body_give_one_window():
    assert len(make_windows([], [1, 2, 3], size=512)) == 1
    assert make_windows([7], [], size=512, eos=9) == [[7, 9]]
    with pytest.raises(ValueError):
        make_windows([], [1], size=64, overlap=64)


def test_doc_scores_max_and_top2():
    vecs = np.array([[1, 0], [0, 1], [0.6, 0.8]], np.float32)
    owner = np.array([0, 0, 1])
    s = doc_scores(vecs, owner, np.array([1, 0], np.float32))
    assert s == {0: pytest.approx(1.0), 1: pytest.approx(0.6)}
    assert doc_scores(vecs, owner, np.array([1, 0], np.float32), top=2)[0] == pytest.approx(0.5)


def test_rerank_promotes_doc_with_a_matching_window():
    vecs = np.array([[0, 1], [1, 0], [0, 1]], np.float32)  # doc 1 has a window matching the query
    owner = np.array([0, 1, 2])
    q = h = np.array([1, 0], np.float32)
    assert rerank([0, 1, 2], [0, 1, 2], vecs, owner, q, h)[0] == 1
