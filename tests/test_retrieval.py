from finrag.retrieval import BM25, rrf, tokenize


def test_tokenize_removes_commas_from_numbers():
    assert tokenize("Revenue 2,67,021 crore") == ["revenue", "267021", "crore"]
    assert tokenize("EPS 136.01") == ["eps", "136.01"]


def test_bm25_finds_the_exact_label():
    docs = ["Employee benefit expenses 1,54,994", "Total assets 1,82,372", "Depreciation 5,560"]
    assert BM25(docs).rank("employee benefit expenses")[0] == 0


def test_bm25_matches_numbers_regardless_of_commas():
    docs = ["Goodwill 9,108", "Inventories 29"]
    assert BM25(docs).rank("9108")[0] == 0


def test_bm25_returns_nothing_without_overlap():
    assert BM25(["Total assets"]).rank("staff spending") == []


def test_rrf_promotes_items_ranked_well_in_both_lists():
    fused = rrf([[3, 1, 2], [1, 3, 2]])
    assert set(fused[:2]) == {1, 3}   # 1 and 3 are near the top of both lists
    assert fused[2] == 2              # 2 is last in both


def test_rrf_prefers_the_item_that_is_first_in_one_list_and_second_in_the_other():
    assert rrf([[7, 8, 9], [7, 9, 8]])[0] == 7


def test_rrf_keeps_items_found_by_only_one_list():
    assert set(rrf([[1], [2]])) == {1, 2}
