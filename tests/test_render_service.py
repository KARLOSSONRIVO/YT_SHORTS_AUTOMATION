import os
from pathlib import Path
import shutil
import subprocess

import pytest

from app.schemas.analysis import ClipCandidate, ClipScoreBreakdown
from app.schemas.media import MediaMetadata, MediaStream
from app.schemas.subtitles import CaptionPlacement, SubtitlePreferences
from app.schemas.vertical_layout import SourceCrop, VerticalLayout
from app.schemas.transcription import TranscriptResult, TranscriptSegment, TranscriptWord
from app.services.render_service import RenderService


@pytest.mark.parametrize(
    ("width", "height", "expected_y", "expected_margin"),
    [(1080, 1920, 0, 10), (1920, 1080, 627, 617), (1080, 1080, 366, 356)],
)
def test_caption_layout_follows_zoomed_video(width, height, expected_y, expected_margin):
    metadata = MediaMetadata(
        media_uri="source.mkv",
        duration_seconds=1,
        has_video=True,
        streams=[MediaStream(index=0, codec_type="video", width=width, height=height)],
    )
    service = RenderService(ffmpeg_client=None, output_dir=".")

    layout = service._compute_layout(metadata)

    assert layout["video_y"] == expected_y
    assert layout["subtitle_margin_bottom"] == expected_margin


@pytest.mark.parametrize("preset, num_cues, font_size, ass_font_size", [
    ("bold_stroke", 1, 24, 29), ("red_highlight", 3, 92, 114), ("karaoke", 3, 120, 149),
])
def test_caption_presets_use_one_visible_cue_at_the_selected_position(tmp_path: Path, preset, num_cues, font_size, ass_font_size):
    output = tmp_path / "captions.ass"
    transcript = TranscriptResult(
        language="en", duration=2, full_text="Watch every word",
        segments=[TranscriptSegment(start=0.2, end=1.6, text="Watch every word", words=[
            TranscriptWord(start=0.2, end=0.8, word="Watch"),
            TranscriptWord(start=0.6, end=1.3, word="every"),
            TranscriptWord(start=1.1, end=1.6, word="word"),
        ])],
    )
    RenderService(None, str(tmp_path))._write_ass(
        subtitle_path=output, transcript=transcript, clip_start=0, clip_end=2,
        subtitle_prefs=SubtitlePreferences(
            preset=preset, font_family="Anton", font_size=font_size, placement=CaptionPlacement(x=0.4, y=0.625),
            highlight_color="#7C3AED" if preset == "karaoke" else "#E53935",
        ),
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    foreground = [line for line in lines if line.startswith("Dialogue: 1,")]
    backdrop = [line for line in lines if line.startswith("Dialogue: 0,")]
    assert len(foreground) == num_cues
    assert len(backdrop) == (num_cues if preset == "karaoke" else 0)
    assert all(line.split(",")[2] == str(ass_font_size) for line in lines if line.startswith("Style: "))
    assert all(r"\pos(432,1200)" in line for line in foreground + backdrop)
    assert all(prior.split(",")[2] <= after.split(",")[1] for prior, after in zip(foreground, foreground[1:]))
    assert all("WATCH" in line and "EVERY" in line and "WORD" in line for line in foreground)
    if preset == "red_highlight":
        assert all(r"\1c&H003539E5" in line for line in foreground)
    if preset == "karaoke":
        assert "&HFFED3A7C" in next(line for line in lines if line.startswith("Style: Backdrop,"))
        assert all(r"\3a&H00&" in line for line in backdrop)
        assert all(r"\1c" not in line for line in foreground)


@pytest.mark.parametrize("family, filename, browser_width, browser_height", [
    ("Anton", "Anton-Regular.ttf", 442, 52),
    ("DejaVu Sans", "DejaVuSans-Bold.ttf", 706, 46),
])
def test_rendered_caption_matches_preview_font_metrics(tmp_path: Path, family, filename, browser_width, browser_height):
    ffmpeg = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for the caption size check")

    fonts = Path(__file__).resolve().parents[1] / "app" / "assets" / "fonts"
    shutil.copyfile(fonts / filename, tmp_path / filename)
    text = "WATCH EVERY WORD"
    RenderService(None, str(tmp_path))._write_ass(
        subtitle_path=tmp_path / "captions.ass",
        transcript=TranscriptResult(language="en", duration=1, full_text=text, segments=[
            TranscriptSegment(start=0, end=1, text=text),
        ]),
        clip_start=0,
        clip_end=1,
        subtitle_prefs=SubtitlePreferences(preset="bold_stroke", font_size=84, font_family=family),
    )
    frame = subprocess.check_output([
        ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=1080x1920",
        "-vf", "subtitles=captions.ass:fontsdir=.", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], cwd=tmp_path)
    xs, ys = zip(*((index % 1080, index // 1080) for index, value in enumerate(frame) if value > 180))
    assert abs(max(xs) - min(xs) + 1 - browser_width) <= 16
    assert abs(max(ys) - min(ys) + 1 - browser_height) <= 3


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080), (1080, 2560), (1919, 1079)])
def test_render_produces_shorts_frame_with_subtitles(tmp_path: Path, size):
    ffmpeg = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for the render integration test")

    def run(command):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        return result

    class TestFFmpeg:
        def is_available(self):
            return True

        def run(self, command):
            run([ffmpeg, *command[1:]])

    width, height = size
    source = tmp_path / "source.mkv"
    run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
        "-i", f"testsrc=size={width}x{height}:rate=1", "-frames:v", "1",
        "-c:v", "ffv1", str(source),
    ])
    service = RenderService(ffmpeg_client=TestFFmpeg(), output_dir=str(tmp_path / "outputs"))
    rendered = service.render_clips(
        media_uri=str(source),
        job_id="test-job",
        project_id="test-project",
        project_title="The World's Clip",
        media_metadata=MediaMetadata(
            media_uri=str(source),
            duration_seconds=1,
            has_video=True,
            streams=[MediaStream(index=0, codec_type="video", width=width, height=height)],
        ),
        transcript=TranscriptResult(
            language="en", duration=1, full_text="Hello world",
            segments=[TranscriptSegment(start=0, end=1, text="Hello world")],
        ),
        clips=[ClipCandidate(start=0, end=1, transcript_excerpt="Hello world", scores=ClipScoreBreakdown())],
        subtitle_prefs=SubtitlePreferences(),
    )

    assert len(rendered) == 1
    assert Path(rendered[0].subtitles_path).is_file()
    decoded = run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", rendered[0].video_path,
        "-map", "0:v:0", "-frames:v", "1", "-f", "framemd5", "-",
    ])
    assert "#dimensions 0: 1080x1920" in decoded.stdout
    assert "#sar 0: 1/1" in decoded.stdout

@pytest.mark.parametrize(("mode", "title", "title_placement"), [
    ("gameplay", None, None),
    ("split", None, None),
    ("facecam", None, None),
    ("gameplay", "It's an unboxing", None),
    ("split", "It's an unboxing \U0001f480", None),
    ("split", "It's an unboxing \U0001f480", {"x": 0.64, "y": 0.55}),
])
def test_vertical_layout_places_camera_and_preserves_audio(tmp_path: Path, mode, title, title_placement):
    ffmpeg = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for the render integration test")

    class TestFFmpeg:
        def run(self, command):
            subprocess.run([ffmpeg, "-loglevel", "error", *command[1:]], check=True)

    source = tmp_path / "source.mkv"
    subprocess.run([
        ffmpeg, "-loglevel", "error", "-y", "-f", "lavfi", "-i",
        "color=red:s=640x360:r=10,drawbox=x=320:y=0:w=320:h=360:color=blue:t=fill",
        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "0.5",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(source),
    ], check=True)
    subtitles = tmp_path / "captions.srt"
    subtitles.write_text("1\n00:00:00,000 --> 00:00:00,500\nTest caption\n", encoding="utf-8")
    output = tmp_path / "short.mp4"
    layout = VerticalLayout(
        mode=mode,
        gameplay=SourceCrop(x=0, y=0, width=0.5, height=1),
        camera=SourceCrop(x=0.5, y=0, width=0.5, height=1),
        title=title,
        titlePlacement=title_placement,
    )
    RenderService(TestFFmpeg(), str(tmp_path))._render_video(
        media_uri=str(source), start=0, end=0.5, subtitle_path=subtitles,
        output_path=output, layout={}, vertical_layout=layout,
    )

    frame = subprocess.check_output([
        ffmpeg, "-loglevel", "error", "-i", str(output), "-frames:v", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    assert len(frame) == 1080 * 1920 * 3
    for x, y, is_camera in [(100, 100, mode != "gameplay"), (800, 100, mode == "split"), (800, 1200, False)]:
        index = (y * 1080 + x) * 3
        red, _, blue = frame[index:index + 3]
        assert (blue > red) == is_camera

    if title:
        end_frame = subprocess.check_output([
            ffmpeg, "-loglevel", "error", "-ss", "0.4", "-i", str(output), "-frames:v", "1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ])
        center_x = round(1080 * title_placement["x"]) if title_placement else 540
        center_y = round(1920 * title_placement["y"]) if title_placement else (640 if mode == "split" else 960)
        for rendered_frame in (frame, end_frame):
            row = (center_y * 1080 + center_x - 100) * 3
            channels = rendered_frame[row:row + 200 * 3]
            pixels = list(zip(channels[::3], channels[1::3], channels[2::3]))
            assert sum(min(pixel) >= 230 for pixel in pixels) >= 20
            assert sum(max(pixel) <= 25 for pixel in pixels) >= 20
            if "\U0001f480" in title:
                # The light purple skull pixels distinguish the emoji from a black-and-white glyph.
                start = (center_y - 32) * 1080 * 3
                stop = (center_y + 32) * 1080 * 3
                band = rendered_frame[start:stop]
                assert sum(
                    red >= 135 and green >= 110 and 12 <= blue - green <= 70
                    for red, green, blue in zip(band[::3], band[1::3], band[2::3])
                ) >= 30
            if title_placement:
                above_split_seam = (632 * 1080 + 540) * 3
                assert rendered_frame[above_split_seam + 2] > rendered_frame[above_split_seam]

    audio = subprocess.check_output([
        ffmpeg, "-loglevel", "error", "-i", str(output), "-map", "0:a:0",
        "-f", "s16le", "-",
    ])
    assert audio
