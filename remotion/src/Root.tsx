import React from "react";
import { Composition } from "remotion";
import { ShortFilmComposition, ShortFilmProps } from "./ShortFilmComposition";

const defaultProps: ShortFilmProps = {
  episodeId: "demo",
  style: "cinematic",
  clips: [],
  narrationUrl: "",
  words: [],
  durationInFrames: 24 * 30,
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="ShortFilm"
      component={ShortFilmComposition}
      durationInFrames={defaultProps.durationInFrames}
      fps={24}
      width={1080}
      height={1920}
      defaultProps={defaultProps}
    />
  );
};
