"use client";

import { useEffect, useState } from "react";
import { health } from "@/lib/api";
import { MODES, type ModeDescriptor, type RAGMode } from "@/lib/modes";

const FALLBACK: RAGMode = "advanced";

// Deep research is off by default: an agent carries it out with the search tools.
// The page offers the mode once the server says that it runs it. ``onRefused`` receives
// the mode to use instead when a saved preference still asks for it.
export function useOfferedModes(
  current?: RAGMode,
  onRefused?: (mode: RAGMode) => void,
): ModeDescriptor[] {
  const [deepResearch, setDeepResearch] = useState<boolean>();
  useEffect(() => {
    health()
      .then((h) => setDeepResearch(h.deep_research === true))
      .catch(() => {});
  }, []);
  useEffect(() => {
    if (deepResearch === false && current === "deep_research") onRefused?.(FALLBACK);
  }, [deepResearch, current, onRefused]);
  return deepResearch ? MODES : MODES.filter((m) => m.id !== "deep_research");
}
