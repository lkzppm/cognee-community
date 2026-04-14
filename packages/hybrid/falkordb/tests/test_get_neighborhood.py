"""Unit tests for FalkorDBAdapter.get_neighborhood().

Verifies the k-hop neighborhood retrieval:
- query shape (depth interpolation, edge_types filter, parallel node/edge fetch)
- result transformation matches the (List[Node], List[EdgeData]) contract from
  GraphDBInterface.get_graph_data()
- early-return paths (empty seeds, no neighbors)

No FalkorDB connection is required — the driver is mocked with a sequenced
side_effect so each of the three queries get_neighborhood issues can return
its own rows.
"""

import asyncio
from unittest.mock import MagicMock

from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter


def _make_adapter_with_sequenced_results(*result_sets):
    """Create a FalkorDBAdapter whose mocked driver returns a different
    ``result_set`` on each successive ``graph.query`` call.
    """
    adapter = object.__new__(FalkorDBAdapter)
    adapter.graph_name = "test_graph"

    mock_graph = MagicMock()
    mock_graph.query.side_effect = [
        MagicMock(result_set=rs) for rs in result_sets
    ]

    mock_driver = MagicMock()
    mock_driver.select_graph.return_value = mock_graph

    adapter.driver = mock_driver
    return adapter, mock_graph


def test_empty_seed_ids_returns_empty_tuple():
    """An empty seed list should short-circuit without touching the driver."""
    adapter = object.__new__(FalkorDBAdapter)
    adapter.graph_name = "test_graph"
    adapter.driver = MagicMock()

    nodes, edges = asyncio.run(adapter.get_neighborhood([]))

    assert nodes == []
    assert edges == []
    adapter.driver.select_graph.assert_not_called()


def test_no_neighbors_returns_seed_only():
    """When the path query returns no neighbors, only seeds are fetched."""
    adapter, mock_graph = _make_adapter_with_sequenced_results(
        [],  # path query: no neighbors found
        [["seed-1", {"id": "seed-1", "name": "Alice"}]],  # nodes query
        [],  # edges query
    )

    nodes, edges = asyncio.run(adapter.get_neighborhood(["seed-1"]))

    assert nodes == [("seed-1", {"id": "seed-1", "name": "Alice"})]
    assert edges == []
    assert mock_graph.query.call_count == 3


def test_one_hop_neighborhood_shape():
    """Standard 1-hop retrieval produces the get_graph_data() shape."""
    adapter, mock_graph = _make_adapter_with_sequenced_results(
        [["neighbor-1"], ["neighbor-2"]],
        [
            ["seed-1", {"id": "seed-1", "name": "Seed"}],
            ["neighbor-1", {"id": "neighbor-1", "name": "N1"}],
            ["neighbor-2", {"id": "neighbor-2", "name": "N2"}],
        ],
        [
            [
                "seed-1",
                "neighbor-1",
                "KNOWS",
                {
                    "source_node_id": "seed-1",
                    "target_node_id": "neighbor-1",
                    "weight": 0.8,
                },
            ],
            [
                "seed-1",
                "neighbor-2",
                "WORKS_WITH",
                {
                    "source_node_id": "seed-1",
                    "target_node_id": "neighbor-2",
                },
            ],
        ],
    )

    nodes, edges = asyncio.run(adapter.get_neighborhood(["seed-1"]))

    assert {nid for nid, _ in nodes} == {"seed-1", "neighbor-1", "neighbor-2"}
    assert len(edges) == 2

    edge_by_target = {edge[1]: edge for edge in edges}
    assert edge_by_target["neighbor-1"][0] == "seed-1"
    assert edge_by_target["neighbor-1"][2] == "KNOWS"
    assert edge_by_target["neighbor-1"][3]["weight"] == 0.8
    assert edge_by_target["neighbor-2"][2] == "WORKS_WITH"


def test_depth_is_interpolated_into_path_query():
    """depth=3 must produce *1..3 in the variable-length path match."""
    adapter, mock_graph = _make_adapter_with_sequenced_results([], [], [])

    asyncio.run(adapter.get_neighborhood(["seed-1"], depth=3))

    path_query_text = mock_graph.query.call_args_list[0][0][0]
    assert "*1..3" in path_query_text


def test_depth_below_one_is_clamped():
    """Depth values below 1 should be clamped to 1 to stay valid Cypher."""
    adapter, mock_graph = _make_adapter_with_sequenced_results([], [], [])

    asyncio.run(adapter.get_neighborhood(["seed-1"], depth=0))

    path_query_text = mock_graph.query.call_args_list[0][0][0]
    assert "*1..1" in path_query_text


def test_edge_types_filter_added_to_path_query():
    """edge_types must inject a TYPE(r) IN $edge_types guard."""
    adapter, mock_graph = _make_adapter_with_sequenced_results([], [], [])

    asyncio.run(
        adapter.get_neighborhood(
            ["seed-1"],
            depth=2,
            edge_types=["KNOWS", "WORKS_WITH"],
        )
    )

    path_query_text, path_params = mock_graph.query.call_args_list[0][0]
    assert "TYPE(r) IN $edge_types" in path_query_text
    assert path_params["edge_types"] == ["KNOWS", "WORKS_WITH"]


def test_edge_types_none_omits_filter():
    """With edge_types=None the path query must not reference edge_types."""
    adapter, mock_graph = _make_adapter_with_sequenced_results([], [], [])

    asyncio.run(adapter.get_neighborhood(["seed-1"]))

    path_query_text, path_params = mock_graph.query.call_args_list[0][0]
    assert "edge_types" not in path_query_text
    assert "edge_types" not in path_params


def test_source_and_target_prefer_edge_properties():
    """source/target must be taken from edge properties when present,
    matching the convention used by get_filtered_graph_data().
    """
    adapter, mock_graph = _make_adapter_with_sequenced_results(
        [["b"]],
        [["a", {"id": "a"}], ["b", {"id": "b"}]],
        [
            [
                "a",
                "b",
                "LINKS",
                {"source_node_id": "canonical-a", "target_node_id": "canonical-b"},
            ],
        ],
    )

    _, edges = asyncio.run(adapter.get_neighborhood(["a"]))

    assert edges[0][0] == "canonical-a"
    assert edges[0][1] == "canonical-b"


def test_non_dict_edge_properties_fall_back_to_empty_dict():
    """If properties(r) returns something unexpected (not a dict), the edge
    should still be emitted with an empty properties dict rather than crashing.
    """
    adapter, mock_graph = _make_adapter_with_sequenced_results(
        [["b"]],
        [["a", {"id": "a"}], ["b", {"id": "b"}]],
        [["a", "b", "LINKS", None]],
    )

    _, edges = asyncio.run(adapter.get_neighborhood(["a"]))

    assert edges == [("a", "b", "LINKS", {})]
