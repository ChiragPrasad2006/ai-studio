"""Persisted values are data. Never derive a command from story text."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Text = Annotated[str, Field(min_length=1, max_length=2000)]
EpisodeId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Stage = Literal[
    "INIT",
    "RESEARCH_DONE",
    "SCRIPT_DONE",
    "ASSETS_DONE",
    "AWAIT_ASSET_CLEANUP",
    "AUDIO_DONE",
    "VIDEO_DONE",
    "EDIT_DONE",
    "AWAIT_APPROVAL",
    "PUBLISHED",
    "REJECTED",
    "PAUSED_DEADLINE",
    "FAILED",
]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )


Lane = Literal["verified_case", "original_format"]
CorroborationTier = Literal["primary", "secondary_multi", "format_inspiration"]


class Topic(Record):
    title: Text
    summary: Text
    corroboration_tier: CorroborationTier = "primary"
    primary_sources: list[str] = []
    secondary_sources: list[str] = []
    verified_quotes: int = Field(default=0, ge=0)
    distinct_domains: int = Field(default=0, ge=0)
    seed_id: str = ""
    lane: Lane = "verified_case"
    caveats: list[str] = []
    unverified_citations: list[str] = []
    untrusted_external_data: Literal[True] = True

    @model_validator(mode="after")
    def validate_corroboration(self):
        if self.corroboration_tier == "primary" and not self.primary_sources:
            raise ValueError("Primary-tier topic requires primary_sources")
        if self.corroboration_tier == "secondary_multi" and (
            self.verified_quotes < 3
            or self.distinct_domains < 2
            or not self.secondary_sources
        ):
            raise ValueError(
                "secondary_multi requires >=3 verified quotes across >=2 domains"
            )
        return self


class Scene(Record):
    idx: int = Field(ge=1)
    phase: Text
    bg_prompt: Text
    image_prompt: Text
    motion_prompt: Text
    voice_line: Text
    bg_path: str = ""
    keyframe_path: str = ""
    audio_path: str = ""
    duration_sec: float = Field(default=0, ge=0)
    clip_path: str = ""


class Metadata(Record):
    title: str = Field(min_length=1, max_length=100)
    hashtags: list[Annotated[str, Field(pattern=r"^#[\w]{1,50}$")]] = Field(
        max_length=20
    )
    description: str = Field(default="", max_length=800)


class Script(Record):
    selected_topic: Text
    characters: list[Text] = Field(min_length=1, max_length=10)
    scenes: list[Scene] = Field(min_length=1, max_length=20)
    publish_metadata: Metadata

    @model_validator(mode="after")
    def validate_script(self):
        for i, scene in enumerate(self.scenes, 1):
            if scene.idx != i or any(
                (
                    scene.bg_path,
                    scene.keyframe_path,
                    scene.clip_path,
                    scene.audio_path,
                    scene.duration_sec,
                )
            ):
                raise ValueError(
                    "Script must be numbered from one and contain no local artifacts"
                )
        return self


class Episode(Record):
    episode_id: EpisodeId
    created_at_ist: datetime
    deadline_ist: datetime
    dry_run: bool = False
    stage: Stage = "INIT"
    story_lane: Lane = "verified_case"
    series_slug: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")
    part_idx: int = Field(default=1, ge=1)
    total_parts: int = Field(default=1, ge=1)

    seed_id: str = ""
    reason_code: str = ""
    topics_verified: list[Topic] = []
    selected_topic: str = ""
    characters: list[str] = []
    character_sheet: str = ""
    gemini_marker: str = ""
    scenes: list[Scene] = []
    captions_srt: str = ""
    final_mp4: str = ""
    editor_backend: Literal["codex_astra", "antigravity_helium", "ffmpeg"] | None = None
    publish_metadata: Metadata | None = None
    duration_sec: float = 0
    stage_timings: dict[str, float] = {}
    checkpoints: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    publishing: dict[
        Literal["instagram", "youtube"], Literal["IN_PROGRESS", "CONFIRMED"]
    ] = {}

    @model_validator(mode="after")
    def validate_series(self):
        if self.part_idx > self.total_parts or (not self.series_slug and self.total_parts != 1):
            raise ValueError("Invalid series numbering")
        if self.series_slug and self.story_lane != "verified_case":
            raise ValueError("Only verified cases can be serialized")
        return self
