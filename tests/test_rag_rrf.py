import math
from types import SimpleNamespace

import pytest

from app.infra import retrieval
from app.mcp_servers import fin_rag_server as rag


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(
        rag, "get_settings", lambda: SimpleNamespace(data_backend="offline", reranker_model=None)
    )


def test_rrf_combines_one_based_ranks_and_scores_missing_channels_once():
    scores = rag.compute_rrf_fusion(["A", "B", "C"], ["B", "D", "A"])
    assert list(scores) == ["B", "A", "D", "C"]
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["C"] == pytest.approx(1 / 63)
    assert scores["D"] == pytest.approx(1 / 62)


def test_rrf_explicit_ranks_duplicates_and_empty_inputs():
    assert rag.compute_rrf_fusion({"a": 2}, {"a": 1}, k=0) == {"a": 1.5}
    assert rag.compute_rrf_fusion([1, 1], [], k=1) == {1: 0.5}
    assert rag.compute_rrf_fusion([], []) == {}
    with pytest.raises(ValueError, match="positive"):
        rag.compute_rrf_fusion({1: 0}, [])


def test_financial_dictionary_keeps_lookup_terms_and_strips_query_punctuation():
    tokens = retrieval.tokenize("资本开支、在建工程 & '现金短债比'，ＣＡＰＥＸ！")
    assert tokens == ["资本开支", "在建工程", "现金短债比", "capex"]


async def test_seed_and_query_share_deterministic_unit_vectors(monkeypatch):
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(embedding_base_url=None))
    text = "资本开支与债务契约"
    first, second = await retrieval.embed_texts([text, "归母净利润"])
    assert first == list(retrieval.deterministic_embedding(text))
    assert first != second
    assert len(first) == len(second) == 1024
    assert math.hypot(*first) == pytest.approx(1.0)


async def test_offline_hybrid_uses_all_metadata_filters_and_returns_provenance(offline):
    hits = await rag.search_financial_docs("经营活动现金流 资本开支 剪刀差", "300750", 2025, "年报")
    assert "资本开支" in hits[0]["content"]
    assert hits[0]["scope"] == "consolidated"
    for hit in hits:
        assert (hit["stock_code"], hit["report_year"], hit["doc_type"]) == ("300750", 2025, "年报")
        assert hit["cite_id"] == f"doc:{hit['chunk_id']}"
        assert hit["page_no"] > 0 and hit["source"] and hit["rrf_score"] > 0
        assert hit["retrieval_backend"] == "offline"


async def test_year_only_limits_and_empty_results(offline):
    hits = await rag.search_financial_docs("应收账款账龄", report_year=2024, top_k=2)
    assert len(hits) == 2
    assert all(hit["report_year"] == 2024 for hit in hits)
    assert "应收账款" in hits[0]["content"]
    assert await rag.search_financial_docs("资产负债率", stock_code="000000") == []
    assert await rag.search_financial_docs("---") == []
    with pytest.raises(ValueError, match="top_k"):
        await rag.search_financial_docs("债务契约", top_k=0)


async def test_reranker_accepts_scores_and_degrades_to_rrf(monkeypatch):
    settings = SimpleNamespace(data_backend="offline", reranker_model="local-cross-encoder")
    monkeypatch.setattr(rag, "get_settings", lambda: settings)
    encoder = SimpleNamespace(predict=lambda pairs, **kwargs: list(range(len(pairs))))
    monkeypatch.setattr(rag, "_cross_encoder", lambda model: encoder)
    hits = await rag.search_financial_docs("现金流", "300750", 2025, top_k=2)
    assert hits[0]["rerank_score"] > hits[1]["rerank_score"]

    def missing_model(model):
        raise OSError("model not cached")

    monkeypatch.setattr(rag, "_cross_encoder", missing_model)
    hits = await rag.search_financial_docs("现金流", "300750", 2025, top_k=2)
    assert all("rerank_score" not in hit for hit in hits)
    assert hits[0]["rrf_score"] >= hits[1]["rrf_score"]
