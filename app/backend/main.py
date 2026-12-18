import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .core.artifacts import artifact_status
from .core.config import load_config
from .core.errors import ArtifactUnavailable
from .core.paths import FRONTEND_DIST
from .core.registry import discover_features

logging.basicConfig(level=logging.INFO)


def create_app() -> FastAPI:
    features, failed = discover_features()
    config = load_config()["app"]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for item in failed:
            logging.getLogger("app").warning("Skipped feature %(id)s: %(error)s", item)
        yield

    api = FastAPI(title=config["title"], lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
    api.state.features = features

    @api.exception_handler(ArtifactUnavailable)
    def unavailable(_: Request, error: ArtifactUnavailable):
        return JSONResponse(status_code=503, content={"detail": str(error), "hint": error.hint})

    @api.get("/api/meta")
    def meta():
        return {
            "title": config["title"],
            "subtitle": config["subtitle"],
            "repository": config["repository"],
            "features": [item.manifest() for item in features],
            "failed": failed,
        }

    @api.get("/api/health")
    def health():
        return {"status": "ok", "artifacts": artifact_status()}

    for item in features:
        if item.router is not None:
            api.include_router(item.router, prefix=f"/api/{item.id}", tags=[item.id])

    if FRONTEND_DIST.exists():
        api.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @api.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(status_code=404)
            target = (FRONTEND_DIST / path).resolve()
            if target.is_file() and FRONTEND_DIST.resolve() in target.parents:
                return FileResponse(target)
            return FileResponse(FRONTEND_DIST / "index.html")

    return api


app = create_app()
