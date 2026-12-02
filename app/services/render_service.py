from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from app.core.exceptions import IntegrationError
from app.schemas.analysis import ClipCandidate
from app.schemas.media import MediaMetadata
from app.schemas.subtitles import SubtitlePreferences
from app.schemas.transcription import TranscriptResult, TranscriptWord
from app.schemas.vertical_layout import VerticalLayout
from app.schemas.workflow import RenderedClipResult
from app.utils.subtitle_fonts import resolve_ass_font_size, resolve_render_font_family
from app.utils.output_paths import dated_stage_output_dir, output_url


@dataclass(slots=True)
class WordBlock:
    start: float
    end: float
    words: list[TranscriptWord]
    lines: list[list[TranscriptWord]]


class RenderService:
    WORD_LEAD_IN_SECONDS = 0.35
    VIDEO_ZOOM_FACTOR = 1.10
    MUSIC_MIN_START_OFFSET_SECONDS = 10.0
    MUSIC_MAX_START_OFFSET_SECONDS = 15.0
    def __init__(self, ffmpeg_client, output_dir: str) -> None:
        self.ffmpeg_client = ffmpeg_client
        self.output_dir = Path(output_dir)

    def render_clips(
        self,
        *,
        media_uri: str,
        job_id: str,
        project_id: str | None,
        project_title: str | None,
        media_metadata: MediaMetadata,
        transcript: TranscriptResult,
        clips: list[ClipCandidate],
        subtitle_prefs: SubtitlePreferences,
        vertical_layout: VerticalLayout | None = None,
        exact_timing: bool = False,
    ) -> list[RenderedClipResult]:
        if not self.ffmpeg_client.is_available():
            raise IntegrationError("ffmpeg is required to render final Shorts clips.")

        clips_dir = dated_stage_output_dir(
            output_dir=self.output_dir,
            output_bucket="clipping",
            project_title=project_title,
            project_id=project_id or job_id,
            stage_name="clips",
        )
        clips_dir.mkdir(parents=True, exist_ok=True)
        layout = (
            {"subtitle_margin_bottom": 10}
            if vertical_layout else self._compute_layout(media_metadata)
        )

        rendered: list[RenderedClipResult] = []
        for index, clip in enumerate(clips, start=1):
            clip_basename = self._clip_basename(
                job_id=job_id,
                index=index,
                title_hint=clip.title_hint,
            )
            subtitle_path = clips_dir / f"{clip_basename}.ass"
            output_path = clips_dir / f"{clip_basename}.mp4"
            render_start = clip.start if exact_timing else max(clip.start - self.WORD_LEAD_IN_SECONDS, 0.0)
            render_end = clip.end
            self._write_ass(
                subtitle_path=subtitle_path,
                transcript=transcript,
                clip_start=render_start,
                clip_end=render_end,
                subtitle_prefs=subtitle_prefs,
            )
            self._render_video(
                media_uri=media_uri,
                start=render_start,
                end=render_end,
                subtitle_path=subtitle_path,
                output_path=output_path,
                layout=layout,
                vertical_layout=vertical_layout,
            )
            rendered.append(
                RenderedClipResult(
                    clip_index=index,
                    start=round(render_start, 2),
                    end=round(render_end, 2),
                    title_hint=clip.title_hint,
                    score=clip.scores.total_score,
                    video_path=str(output_path.resolve()),
                    video_url=output_url(output_dir=self.output_dir, file_path=output_path),
                    subtitles_path=str(subtitle_path.resolve()),
                )
            )

        return rendered

    def _render_video(
        self,
        *,
        media_uri: str,
        start: float,
        end: float,
        subtitle_path: Path,
        output_path: Path,
        layout: dict,
        vertical_layout: VerticalLayout | None = None,
    ) -> None:
        duration = max(end - start, 0.1)
        escaped_subtitle_path = self._escape_filter_path(subtitle_path)
        fonts_dir = self._escape_filter_path(Path(__file__).resolve().parents[1] / "assets" / "fonts")
        subtitle_filter = f"subtitles=filename='{escaped_subtitle_path}':fontsdir='{fonts_dir}'"
        video_filter = (
            "scale=1080:1920:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"scale=trunc(iw*{self.VIDEO_ZOOM_FACTOR}/2)*2:trunc(ih*{self.VIDEO_ZOOM_FACTOR}/2)*2,"
            # Zoom can overflow either dimension; crop before padding, then
            # center using the actual filtered dimensions rather than metadata.
            "crop=min(iw\\,1080):min(ih\\,1920):(iw-ow)/2:(ih-oh)/2,"
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black,"
            "setsar=1,"
            f"{subtitle_filter}"
        )

        title = vertical_layout.title if vertical_layout else None
        with (TemporaryDirectory(dir=output_path.parent) if title else nullcontext()) as temp_dir:
            command = ["ffmpeg", "-y", "-ss", str(start), "-t", str(duration), "-i", media_uri]
            portrait_filters = subtitle_filter
            if title and temp_dir is not None and vertical_layout:
                title_path = Path(temp_dir) / "title.png"
                width, height = self._write_title_card(title, title_path)
                command.extend(["-i", str(title_path)])
                position = vertical_layout.title_placement
                center_x = position.x * 1080 if position else 540
                center_y = position.y * 1920 if position else (640 if vertical_layout.mode == "split" else 960)
                left = round(max(0, min(1080 - width, center_x - width / 2)))
                top = round(max(0, min(1920 - height, center_y - height / 2)))
                portrait_filters += f"[captioned];[captioned][1:v]overlay={left}:{top}"

            if vertical_layout:
                command.extend([
                    "-filter_complex_threads", "1", "-filter_complex",
                    vertical_layout.filter_graph(portrait_filters),
                    "-map", "[portrait]", "-map", "0:a:0?",
                ])
            else:
                command.extend(["-vf", video_filter])
            command.extend([
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-c:a", "aac", "-movflags", "+faststart", str(output_path),
            ])
            self.ffmpeg_client.run(command)

    def _write_title_card(self, title: str, path: Path) -> tuple[int, int]:
        # Match the editor's title card on the 1080 × 1920 frame.
        assets = Path(__file__).resolve().parents[1] / "assets"
        font_file = assets / "fonts" / "DejaVuSans-Bold.ttf"
        skull = "\U0001f480"
        runs = re.split(r"(\U0001f480)[\ufe0e\ufe0f]?", title)
        font_size = 64
        max_text_width = 932
        font = ImageFont.truetype(str(font_file), font_size)

        def advance(run: str) -> float:
            return font_size if run == skull else font.getlength(run)

        text_width = sum(advance(run) for run in runs)
        if text_width > max_text_width:
            font_size = int(font_size * max_text_width / text_width)
            font = ImageFont.truetype(str(font_file), font_size)

        positions = []
        x = 0.0
        emoji_top = -round(font_size * 0.85)
        for run in filter(None, runs):
            if run == skull:
                bounds = (0, emoji_top, font_size, emoji_top + font_size)
            else:
                bounds = font.getbbox(run, anchor="ls")
            positions.append((run, round(x), bounds))
            x += advance(run)

        left = min(x + box[0] for _, x, box in positions)
        right = max(x + box[2] for _, x, box in positions)
        top = min(box[1] for _, _, box in positions)
        bottom = max(box[3] for _, _, box in positions)
        image = Image.new("RGBA", (right - left + 40, bottom - top + 24))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0, 0, image.width - 1, image.height - 1), radius=16, fill="white")
        baseline = 12 - top
        emoji = None
        if skull in runs:
            # The bundled Microsoft Fluent Emoji artwork keeps the export independent of system fonts.
            with Image.open(assets / "emoji" / "skull.png") as source:
                emoji = source.convert("RGBA").resize((font_size, font_size), Image.Resampling.LANCZOS)
        for run, run_x, _ in positions:
            origin_x = 20 - left + run_x
            if run == skull and emoji is not None:
                image.alpha_composite(emoji, (origin_x, baseline + emoji_top))
            else:
                draw.text((origin_x, baseline), run, font=font, fill="black", anchor="ls")
        image.save(path)
        return image.size

    def _write_ass(
        self,
        *,
        subtitle_path: Path,
        transcript: TranscriptResult,
        clip_start: float,
        clip_end: float,
        subtitle_prefs: SubtitlePreferences,
    ) -> None:
        blocks = self._build_word_blocks(
            transcript=transcript,
            clip_start=clip_start,
            clip_end=clip_end,
            max_chars_per_line=subtitle_prefs.max_chars_per_line,
            max_lines=subtitle_prefs.max_lines,
        )

        lines = [
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1080",
            "PlayResY: 1920",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            self._ass_style_line(subtitle_prefs),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]

        if subtitle_prefs.preset == "karaoke":
            lines.insert(lines.index("[Events]") - 1, self._ass_style_line(subtitle_prefs, backdrop=True))

        for index, block in enumerate(blocks):
            next_start = blocks[index + 1].start if index + 1 < len(blocks) else clip_end
            lines.extend(self._build_block_events(block, clip_start, min(block.end, next_start), subtitle_prefs))

        subtitle_path.write_text("\n".join(lines), encoding="utf-8")

    def _build_word_blocks(
        self,
        *,
        transcript: TranscriptResult,
        clip_start: float,
        clip_end: float,
        max_chars_per_line: int,
        max_lines: int,
    ) -> list[WordBlock]:
        clip_words = self._collect_clip_words(transcript, clip_start, clip_end)
        if not clip_words:
            return []

        blocks: list[WordBlock] = []
        current_words: list[TranscriptWord] = []

        for word in clip_words:
            if not current_words:
                current_words = [word]
                continue

            previous = current_words[-1]
            trial_words = current_words + [word]
            gap = word.start - previous.end

            if gap > 0.8 or not self._fits_block(trial_words, max_chars_per_line, max_lines):
                blocks.append(self._make_block(current_words, max_chars_per_line))
                current_words = [word]
                continue

            current_words.append(word)

        if current_words:
            blocks.append(self._make_block(current_words, max_chars_per_line))

        return blocks

    def _collect_clip_words(
        self,
        transcript: TranscriptResult,
        clip_start: float,
        clip_end: float,
    ) -> list[TranscriptWord]:
        words: list[TranscriptWord] = []
        for segment in transcript.segments:
            if segment.end <= clip_start or segment.start >= clip_end:
                continue

            if segment.words:
                for word in segment.words:
                    if word.end <= clip_start or word.start >= clip_end:
                        continue
                    words.append(
                        TranscriptWord(
                            start=max(word.start, clip_start),
                            end=min(word.end, clip_end),
                            word=word.word.strip(),
                            probability=word.probability,
                        )
                    )
                continue

            words.append(
                TranscriptWord(
                    start=max(segment.start, clip_start),
                    end=min(segment.end, clip_end),
                    word=segment.text.strip(),
                    probability=None,
                )
            )

        return sorted((word for word in words if word.word), key=lambda word: word.start)

    def _fits_block(
        self,
        words: list[TranscriptWord],
        max_chars_per_line: int,
        max_lines: int,
    ) -> bool:
        line_count = len(self._arrange_lines(words, max_chars_per_line))
        return line_count <= max_lines

    def _make_block(self, words: list[TranscriptWord], max_chars_per_line: int) -> WordBlock:
        lines = self._arrange_lines(words, max_chars_per_line)
        return WordBlock(
            start=words[0].start,
            end=max(word.end for word in words),
            words=words,
            lines=lines,
        )

    def _arrange_lines(
        self,
        words: list[TranscriptWord],
        max_chars_per_line: int,
    ) -> list[list[TranscriptWord]]:
        lines: list[list[TranscriptWord]] = []
        current_line: list[TranscriptWord] = []
        current_length = 0

        for word in words:
            token = word.word.strip()
            if not token:
                continue

            tentative_length = len(token) if not current_line else current_length + 1 + len(token)
            if current_line and tentative_length > max_chars_per_line:
                lines.append(current_line)
                current_line = [word]
                current_length = len(token)
            else:
                current_line.append(word)
                current_length = tentative_length

        if current_line:
            lines.append(current_line)

        return lines

    def _build_block_events(
        self,
        block: WordBlock,
        clip_start: float,
        block_end: float,
        prefs: SubtitlePreferences,
    ) -> list[str]:
        x = prefs.placement.x if prefs.placement else 0.5
        y = prefs.placement.y if prefs.placement else {
            "top_center": 0.14, "middle_center": 0.50, "bottom_center": 0.86,
        }.get(prefs.position, 0.86)
        placement = rf"{{\an5\q1\pos({round(x * 1080)},{round(y * 1920)})}}"
        static = prefs.preset == "bold_stroke"
        active_words = [None] if static else block.words
        events: list[str] = []
        for index, word in enumerate(active_words):
            begin = word.start if word is not None else block.start
            finish = min(block_end, active_words[index + 1].start) if index + 1 < len(active_words) else block_end
            start_time = self._format_ass_timestamp(max(begin - clip_start, 0.0))
            end_time = self._format_ass_timestamp(max(finish - clip_start, 0.0))
            if finish <= begin or start_time == end_time:
                continue
            if prefs.preset == "karaoke":
                backdrop = self._build_caption_text(block.lines, word, prefs, backdrop=True)
                events.append(f"Dialogue: 0,{start_time},{end_time},Backdrop,,0,0,0,,{placement}{backdrop}")
            text = self._build_caption_text(block.lines, word, prefs)
            events.append(f"Dialogue: 1,{start_time},{end_time},Default,,0,0,0,,{placement}{text}")
        return events

    def _build_caption_text(
        self,
        lines: list[list[TranscriptWord]],
        active_word: TranscriptWord | None,
        prefs: SubtitlePreferences,
        *,
        backdrop: bool = False,
    ) -> str:
        rendered_lines: list[str] = []
        highlight_tag = r"{\3a&H00&}" if backdrop else rf"{{\1c{self._hex_to_ass_color(prefs.highlight_color)}}}"
        restore_tag = r"{\3a&HFF&}" if backdrop else rf"{{\1c{self._hex_to_ass_color(prefs.fill_color)}}}"

        for line in lines:
            tokens: list[str] = []
            for word in line:
                token = word.word.strip()
                token = self._escape_ass_text(token.upper() if prefs.preset != "custom" else token)
                if word is active_word and (backdrop or prefs.preset in ("custom", "red_highlight")):
                    tokens.append(f"{highlight_tag}{token}{restore_tag}")
                else:
                    tokens.append(token)
            rendered_lines.append(" ".join(tokens))

        return r"\N".join(rendered_lines)

    def _clip_basename(
        self,
        *,
        job_id: str,
        index: int,
        title_hint: str | None,
    ) -> str:
        if title_hint:
            sanitized_title = "".join(
                character.lower() if character.isalnum() else "_"
                for character in title_hint.strip()
            )
            sanitized_title = "_".join(part for part in sanitized_title.split("_") if part)
            if sanitized_title:
                return f"{sanitized_title[:48]}_{job_id}"

        return f"clip_{index:02d}_{job_id}"

    def _compute_layout(self, media_metadata: MediaMetadata) -> dict:
        video_stream = next((stream for stream in media_metadata.streams if stream.codec_type == "video"), None)
        source_width = video_stream.width if video_stream and video_stream.width else 1080
        source_height = video_stream.height if video_stream and video_stream.height else 1080

        scale_ratio = min(1080 / source_width, 1920 / source_height)
        scaled_height = int(source_height * scale_ratio) // 2 * 2
        visible_height = min(int(scaled_height * self.VIDEO_ZOOM_FACTOR) // 2 * 2, 1920)

        # Keep the video truly centered vertically in the Shorts canvas.
        video_y = max((1920 - visible_height) // 2, 0)

        # For bottom-center ASS alignment, MarginV is measured from the bottom.
        # This places the caption slightly above the lower edge of the visible video.
        subtitle_margin_bottom = max(1920 - (video_y + visible_height) - 10, 10)

        return {
            "video_y": video_y,
            "subtitle_margin_bottom": subtitle_margin_bottom,
        }

    def _ass_style_line(self, prefs: SubtitlePreferences, *, backdrop: bool = False) -> str:
        family = resolve_render_font_family(prefs.font_family)
        name = "Backdrop" if backdrop else "Default"
        fill = "&HFFFFFFFF" if backdrop else self._hex_to_ass_color(prefs.fill_color)
        outline = self._hex_to_ass_color(prefs.highlight_color).replace("&H00", "&HFF", 1) if backdrop else self._hex_to_ass_color(prefs.stroke_color)
        return (
            f"Style: {name},{family},"
            f"{resolve_ass_font_size(prefs.font_size, family)},"
            f"{fill},{fill},{outline},&HFF000000,"
            f"{0 if family == 'Anton' else 1},0,0,0,100,100,0,0,"
            f"{3 if backdrop else 1},{8 if backdrop else 4},0,5,54,54,0,1"
        )

    def _format_ass_timestamp(self, seconds: float) -> str:
        total_centiseconds = int(round(seconds * 100))
        hours = total_centiseconds // 360000
        minutes = (total_centiseconds % 360000) // 6000
        secs = (total_centiseconds % 6000) // 100
        centis = total_centiseconds % 100
        return f"{hours}:{minutes:02}:{secs:02}.{centis:02}"

    def _escape_filter_path(self, path: Path) -> str:
        escaped = path.resolve().as_posix().replace("\\", "/")
        escaped = escaped.replace(":", r"\:")
        escaped = escaped.replace("'", r"'\\\''")
        return escaped

    def _escape_ass_text(self, text: str) -> str:
        escaped = text.replace("\\", r"\\")
        escaped = escaped.replace("{", r"\{")
        escaped = escaped.replace("}", r"\}")
        return escaped

    def _hex_to_ass_color(self, value: str) -> str:
        cleaned = value.strip().lstrip("#")
        if len(cleaned) != 6:
            return "&H00FFFFFF"
        rr, gg, bb = cleaned[0:2], cleaned[2:4], cleaned[4:6]
        return f"&H00{bb}{gg}{rr}"

    def mix_audio_with_music(
        self,
        *,
        narration_path: Path,
        music_path: Path,
        output_path: Path,
        ducking: bool = True,
        music_volume: float = 0.15,
    ) -> None:
        if not music_path.exists():
            raise IntegrationError("Background music track was not found.")

        music_volume = min(max(music_volume, 0.0), 1.0)
        narration_duration = self._audio_duration(narration_path)
        if narration_duration is None:
            raise IntegrationError("Narration duration could not be determined for music mixing.")
        music_start_offset = round(
            random.uniform(self.MUSIC_MIN_START_OFFSET_SECONDS, self.MUSIC_MAX_START_OFFSET_SECONDS),
            2,
        )
        narration_filter = "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[narr]"
        music_filter = (
            f"[1:a]aresample=44100,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=start={music_start_offset}:duration={narration_duration},"
            f"asetpts=PTS-STARTPTS,volume={music_volume}[music]"
        )

        if ducking:
            filter_complex = (
                f"{narration_filter};"
                f"{music_filter};"
                "[music][narr]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
                "[narr][ducked]amix=inputs=2:duration=first:dropout_transition=0,"
                "alimiter=limit=0.95[aout]"
            )
        else:
            filter_complex = (
                f"{narration_filter};"
                f"{music_filter};"
                "[narr][music]amix=inputs=2:duration=first:dropout_transition=0,"
                "alimiter=limit=0.95[aout]"
            )

        self.ffmpeg_client.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(narration_path),
                "-stream_loop",
                "-1",
                "-i",
                str(music_path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[aout]",
                "-c:a",
                "pcm_s16le",
                str(output_path),
            ]
        )

    def _audio_duration(self, audio_path: Path) -> float | None:
        try:
            import wave

            with wave.open(str(audio_path), "rb") as audio_file:
                frame_count = audio_file.getnframes()
                frame_rate = audio_file.getframerate()
                if frame_rate <= 0:
                    return None
                return round(frame_count / float(frame_rate), 2)
        except (FileNotFoundError, wave.Error):
            return None

    def load_ai_ambience_tracks(self, ambience_paths: list[str] | None) -> list[Path]:
        tracks: list[Path] = []
        for raw_path in ambience_paths or []:
            path = Path(raw_path)
            if path.exists():
                tracks.append(path.resolve())
        return tracks

    def mix_audio_with_ambience(
        self,
        *,
        narration_path: Path,
        ambience_paths: list[Path],
        output_path: Path,
        music_path: Path | None = None,
        sfx_paths: list[Path] | None = None,
        ducking: bool = True,
        music_volume: float = 0.15,
        ambience_volume: float = 0.08,
        narration_volume: float = 1.0,
        fade_seconds: float = 1.5,
    ) -> None:
        narration_duration = self._audio_duration(narration_path)
        if narration_duration is None:
            raise IntegrationError("Narration duration could not be determined for ambience mixing.")

        music_volume = min(max(music_volume, 0.0), 1.0)
        ambience_volume = min(max(ambience_volume, 0.0), 1.0)
        narration_volume = min(max(narration_volume, 0.0), 2.0)
        sfx_paths = sfx_paths or []

        command = ["ffmpeg", "-y", "-i", str(narration_path)]
        filter_parts = [
            "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={narration_volume}[narr]"
        ]
        bed_labels: list[str] = []
        input_index = 1

        if music_path and music_path.exists():
            music_start_offset = round(
                random.uniform(self.MUSIC_MIN_START_OFFSET_SECONDS, self.MUSIC_MAX_START_OFFSET_SECONDS),
                2,
            )
            command.extend(["-stream_loop", "-1", "-i", str(music_path)])
            filter_parts.append(
                f"[{input_index}:a]aresample=44100,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"atrim=start={music_start_offset}:duration={narration_duration},"
                f"asetpts=PTS-STARTPTS,volume={music_volume}[music]"
            )
            bed_labels.append("[music]")
            input_index += 1

        fade_out_start = max(narration_duration - fade_seconds, 0.0)
        for ambience_index, ambience_path in enumerate(ambience_paths):
            if not ambience_path.exists():
                continue
            command.extend(["-stream_loop", "-1", "-i", str(ambience_path)])
            label = f"amb{ambience_index}"
            filter_parts.append(
                f"[{input_index}:a]aresample=44100,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"atrim=duration={narration_duration},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_seconds},"
                f"afade=t=out:st={fade_out_start}:d={fade_seconds},"
                f"volume={ambience_volume}[{label}]"
            )
            bed_labels.append(f"[{label}]")
            input_index += 1

        for sfx_index, sfx_path in enumerate(sfx_paths):
            if not sfx_path.exists():
                continue
            command.extend(["-i", str(sfx_path)])
            label = f"sfx{sfx_index}"
            filter_parts.append(
                f"[{input_index}:a]aresample=44100,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"atrim=duration={narration_duration},asetpts=PTS-STARTPTS[{label}]"
            )
            bed_labels.append(f"[{label}]")
            input_index += 1

        if bed_labels:
            filter_parts.append(
                "".join(bed_labels)
                + f"amix=inputs={len(bed_labels)}:duration=first:dropout_transition=0[bed]"
            )
            if ducking:
                filter_parts.append(
                    "[bed][narr]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[duckedbed]"
                )
                filter_parts.append(
                    "[narr][duckedbed]amix=inputs=2:duration=first:dropout_transition=0,"
                    "alimiter=limit=0.95[aout]"
                )
            else:
                filter_parts.append(
                    "[narr][bed]amix=inputs=2:duration=first:dropout_transition=0,"
                    "alimiter=limit=0.95[aout]"
                )
        else:
            filter_parts.append("[narr]alimiter=limit=0.95[aout]")

        command.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[aout]",
                "-c:a",
                "pcm_s16le",
                str(output_path),
            ]
        )
        self.ffmpeg_client.run(command)
