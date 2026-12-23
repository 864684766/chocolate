"""喂养 API 冒烟测试。"""

from fastapi.testclient import TestClient

from app.api import create_app


def test_capabilities_endpoint() -> None:
    """GET /feed/v1/capabilities 应返回分组。"""
    client = TestClient(create_app())
    response = client.get("/feed/v1/capabilities")
    assert response.status_code == 200
    payload = response.json()
    assert "supported_extensions" in payload
    assert "groups" in payload
    assert len(payload["groups"]) >= 1


def test_health_endpoint() -> None:
    """GET /health 应返回服务状态。"""
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "巧克力-feed"
