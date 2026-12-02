from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from app.schemas.subtitles import CaptionPlacement


class SourceCrop(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(ge=0.01, le=1)
    height: float = Field(ge=0.01, le=1)

    @model_validator(mode="after")
    def check_bounds(self):
        if self.x + self.width > 1.000001 or self.y + self.height > 1.000001:
            raise ValueError("Crop must fit inside the source frame.")
        return self

    def filters(self, width: int, height: int) -> str:
        return (
            f"crop=max(2\\,trunc(iw*{self.width}/2)*2):"
            f"max(2\\,trunc(ih*{self.height}/2)*2):iw*{self.x}:ih*{self.y},"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,"
            f"crop={width}:{height},setsar=1"
        )


class VerticalLayout(BaseModel):
    mode: Literal["split", "facecam", "gameplay"]
    gameplay: SourceCrop
    camera: SourceCrop | None = None
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^\r\n]+$")
    ] | None = None
    title_placement: CaptionPlacement | None = Field(default=None, alias="titlePlacement")

    @model_validator(mode="after")
    def check_camera(self):
        if self.mode != "gameplay" and self.camera is None:
            raise ValueError("This layout requires a camera crop.")
        return self

    def filter_graph(self, output_filters: str) -> str:
        if self.mode == "gameplay" or self.camera is None:
            layers = f"[0:v]{self.gameplay.filters(1080, 1920)},"
        elif self.mode == "split":
            layers = (
                "[0:v]split=2[game][cam];"
                f"[game]{self.gameplay.filters(1080, 1280)}[bottom];"
                f"[cam]{self.camera.filters(1080, 640)}[top];"
                "[top][bottom]vstack=inputs=2,"
            )
        else:
            layers = (
                "[0:v]split=2[game][cam];"
                f"[game]{self.gameplay.filters(1080, 1920)}[base];"
                f"[cam]{self.camera.filters(378, 250)}[inset];"
                "[base][inset]overlay=36:36,"
            )
        return f"{layers}{output_filters}[portrait]"
