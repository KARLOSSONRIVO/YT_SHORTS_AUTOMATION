import shutil
from fastapi import APIRouter
from app.core.concurrency import run_blocking
from app.schemas.faceless_video import ProjectOutputCleanupRequest, ProjectOutputCleanupResponse
from app.utils.output_paths import iter_project_output_roots

router = APIRouter(prefix="/faceless")

@router.post("/cleanup-project-output", response_model=ProjectOutputCleanupResponse)
async def cleanup_project_output(
    payload: ProjectOutputCleanupRequest,
) -> ProjectOutputCleanupResponse:
    from app.core.config import get_settings

    settings = get_settings()
    output_roots = iter_project_output_roots(
        output_dir=settings.output_dir,
        project_title=payload.project_title,
        project_id=payload.project_id,
        output_bucket=payload.output_bucket,
    )
    def _remove_output_roots() -> bool:
        for output_root in output_roots:
            if output_root.exists():
                shutil.rmtree(output_root, ignore_errors=True)
        return all(not output_root.exists() for output_root in output_roots)

    deleted = await run_blocking(_remove_output_roots)
    return ProjectOutputCleanupResponse(project_id=payload.project_id, deleted=deleted)

