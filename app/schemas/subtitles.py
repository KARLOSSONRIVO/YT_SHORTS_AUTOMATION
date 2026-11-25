from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.transcription import TranscriptResult


CaptionPreset = Literal["bold_stroke", "red_highlight", "karaoke", "custom"]


class CaptionPlacement(BaseModel):
    x: float = Field(ge=0.05, le=0.95)
    y: float = Field(ge=0.05, le=0.95)


class SubtitlePreferences(BaseModel):
    preset: CaptionPreset = "custom"
    placement: CaptionPlacement | None = None
    font_family: str = "DejaVu Sans"
    font_size: int = 92
    fill_color: str = "#FFFFFF"
    stroke_color: str = "#000000"
    highlight_color: str = "#FFFFFF"
    position: str = "middle_center"
    max_chars_per_line: int = 18
    max_lines: int = 2


class SubtitleSegment(BaseModel):
    start: float
    end: float
    text: str


class SubtitleGenerationRequest(BaseModel):
    job_id: str
    transcript: TranscriptResult
    clip_start: Optional[float] = None
    clip_end: Optional[float] = None
    max_chars_per_line: int = 28
    max_lines: int = 2


class SubtitleGenerationResponse(BaseModel):
    job_id: str
    subtitles: list[SubtitleSegment] = Field(default_factory=list)
