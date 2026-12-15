import React from "react";
import {
  AbsoluteFill,
  Audio,
  OffthreadVideo,
  Sequence,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

export interface WordTiming {
  word: string;
  start: number;
  end: number;
}

export interface ClipItem {
  src: string;
  durationSec: number;
}

export interface ShortFilmProps {
  episodeId: string;
  style: "cinematic" | "horror" | "news2050";
  clips: ClipItem[];
  narrationUrl: string;
  bgmUrl?: string;
  words: WordTiming[];
  durationInFrames: number;
}

export const ShortFilmComposition: React.FC<ShortFilmProps> = ({
  style,
  clips,
  narrationUrl,
  bgmUrl,
  words,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const currentSec = frame / fps;

  const activeWordIdx = words.findIndex(
    (w) => currentSec >= w.start && currentSec <= w.end + 0.08
  );

  let cursorFrames = 0;

  return (
    <AbsoluteFill style={{ backgroundColor: "#000" }}>
      {clips.map((clip, idx) => {
        const durFrames = Math.max(1, Math.round(clip.durationSec * fps));
        const from = cursorFrames;
        cursorFrames += durFrames;
        return (
          <Sequence key={idx} from={from} durationInFrames={durFrames}>
            <OffthreadVideo
              src={clip.src}
              style={{ width: "100%", height: "100%", objectFit: "cover" }}
            />
          </Sequence>
        );
      })}

      {style === "horror" && (
        <AbsoluteFill
          style={{
            background:
              "radial-gradient(circle, rgba(0,0,0,0) 45%, rgba(0,0,0,0.72) 100%)",
            pointerEvents: "none",
          }}
        />
      )}

      {style === "news2050" && (
        <div
          style={{
            position: "absolute",
            top: 48,
            left: 36,
            right: 36,
            padding: "14px 20px",
            background: "rgba(11, 26, 46, 0.78)",
            borderLeft: "4px solid #38bdf8",
            color: "#e0f2fe",
            fontFamily: "monospace",
            fontSize: 26,
            letterSpacing: 1.5,
          }}
        >
          GLOBAL BROADCAST // 2050.12
        </div>
      )}

      {/* Word-level animated captions */}
      {activeWordIdx >= 0 && (
        <div
          style={{
            position: "absolute",
            bottom: 240,
            left: 60,
            right: 60,
            textAlign: "center",
            fontFamily: "sans-serif",
            fontWeight: 800,
            fontSize: 64,
            color: style === "news2050" ? "#66f2ff" : "#ffffff",
            textShadow: "0 4px 18px rgba(0,0,0,0.9)",
          }}
        >
          {words[activeWordIdx].word}
        </div>
      )}

      {narrationUrl && <Audio src={narrationUrl} />}
      {bgmUrl && <Audio src={bgmUrl} volume={0.12} />}
    </AbsoluteFill>
  );
};
