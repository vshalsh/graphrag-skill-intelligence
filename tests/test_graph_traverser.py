from src.retrieval.graph_traverser import GraphTraverser


def test_empty_seeds_returns_empty(mock_neo4j_driver):
    traverser = GraphTraverser(mock_neo4j_driver)
    assert traverser.community_summaries([]) == []
    mock_neo4j_driver.session.assert_not_called()


def test_traverser_issues_cypher_with_seed_ids(mock_neo4j_driver):
    traverser = GraphTraverser(mock_neo4j_driver)
    traverser.community_summaries(["vishal-sharma"])

    session = mock_neo4j_driver.session.return_value
    cypher, kwargs = session.run.call_args[0][0], session.run.call_args[1]
    assert "MATCH" in cypher
    assert "*1..2" in cypher
    assert kwargs["seed_ids"] == ["vishal-sharma"]


def test_traverser_formats_records(mock_neo4j_driver):
    record = {
        "seed_name": "Vishal Sharma",
        "seed_labels": ["Professional"],
        "rel_types": ["HAS_SKILL"],
        "neighbor_name": "PySpark",
        "neighbor_labels": ["Skill"],
    }
    session = mock_neo4j_driver.session.return_value
    session.run.return_value = iter([record])

    traverser = GraphTraverser(mock_neo4j_driver)
    summaries = traverser.community_summaries(["vishal-sharma"])

    assert summaries == [
        "(Professional:Vishal Sharma) -[HAS_SKILL]-> (Skill:PySpark)"
    ]
