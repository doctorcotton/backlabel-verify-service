from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.app import app


async def test_health_endpoint_returns_ok() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ready_checks_pi_sidecar_only_when_pi_can_be_selected(
    monkeypatch,
) -> None:
    monkeypatch.setenv("BACKLABEL_AGENT_RUNTIME_ENGINE", "pi_agent")
    monkeypatch.setenv(
        "BACKLABEL_PI_SOCKET_PATH",
        "/tmp/backlabel-pi-sidecar-does-not-exist.sock",
    )
    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        health = await client.get("/health")
        ready = await client.get("/ready")

    assert health.status_code == 200
    assert ready.status_code == 503
    assert ready.json()["checks"]["pi_sidecar"] == "failed"
