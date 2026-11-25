import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.pipelines.highlight_pipeline import HighlightPipeline
from app.schemas.analysis import AnalyzeRequest, ClipCandidate, ClipScoreBreakdown
from app.schemas.media import MediaMetadata
from app.schemas.transcription import TranscriptResult
from app.services.clip_ranking_service import ClipRankingService


@pytest.mark.parametrize(
    ("duration", "top_k", "starts"),
    [(90, None, [0]), (600, None, [0, 45, 75]), (600, 2, [0, 18]), (600, None, [])],
)
def test_clip_count_uses_duration_and_distinct_candidates(duration, top_k, starts):
    candidates = [
        ClipCandidate(start=start, end=start + 30, transcript_excerpt="Highlight", scores=ClipScoreBreakdown())
        for start in (0, 18, 45, 75)
    ] if starts else []
    pipeline = HighlightPipeline(
        metadata_service=SimpleNamespace(read=Mock(return_value=MediaMetadata(
            media_uri="source.mp4", duration_seconds=duration, has_audio=True,
        ))),
        media_prep_service=SimpleNamespace(prepare=Mock(return_value="source.wav")),
        transcription_service=SimpleNamespace(transcribe=AsyncMock(return_value=TranscriptResult(
            language="en", duration=duration, segments=[], full_text="Highlight",
        ))),
        transcript_segmentation_service=SimpleNamespace(build_windows=Mock(return_value=[])),
        silence_detection_service=SimpleNamespace(detect=Mock(return_value=[])),
        hook_scoring_service=SimpleNamespace(score=Mock(return_value=0.0)),
        keyword_scoring_service=SimpleNamespace(score=Mock(return_value=0.0)),
        speech_intensity_service=SimpleNamespace(score=Mock(return_value=0.0)),
        clip_detection_service=SimpleNamespace(generate_candidates=Mock(return_value=candidates)),
        clip_ranking_service=ClipRankingService(),
        subtitle_formatting_service=SimpleNamespace(build_from_transcript=Mock(return_value=[])),
    )
    response = asyncio.run(pipeline.run(AnalyzeRequest(job_id="job", media_uri="source.mp4", top_k=top_k)))
    assert [clip.start for clip in response.clips] == starts
