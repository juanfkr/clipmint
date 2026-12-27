export type Layout = "face" | "fit" | "split";
export type State = "queued" | "running" | "done" | "failed";
export type Stage = "import" | "audio" | "transcribe" | "select" | "render";

export interface Clip {
  index: number;
  start: number;
  end: number;
  title: string;
  reason: string;
  score: number;
  /** Null until the clip is rendered; "mixed" when it varies between scenes. */
  layout: Layout | "mixed" | null;
  /** Null when each scene gets the layout that suits it. */
  chosen_layout: Layout | null;
  cut_pauses: boolean;
  /** Seconds in the rendered file, after cutting pauses. */
  length: number | null;
  revision: number;
}

export interface ClipEdit {
  start: number;
  end: number;
  layout: Layout | null;
  cut_pauses: boolean;
}

export interface Sentence {
  start: number;
  end: number;
  text: string;
}

export interface Video {
  status: {
    id: string;
    title: string;
    state: State;
    stage: Stage | null;
    progress: number;
    error: string | null;
  };
  clips: Clip[];
  pending_edits: Record<string, ClipEdit>;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `Erro ${response.status}`);
  }
  return response.status === 202 ? (undefined as T) : response.json();
}

function json(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export const listVideos = () => request<Video[]>("/videos");

export const importUrl = (url: string, terms: string) =>
  request<Video>("/videos", json("POST", { url, terms }));

export const retry = (id: string) => request<void>(`/videos/${id}/retry`, { method: "POST" });

export const listSentences = (id: string) => request<Sentence[]>(`/videos/${id}/sentences`);

export const editClip = (id: string, index: number, edit: ClipEdit) =>
  request<void>(`/videos/${id}/clips/${index}`, json("PUT", edit));

/** Upload a file; uses XMLHttpRequest because fetch does not report upload progress. */
export function upload(
  file: File,
  terms: string,
  onProgress: (fraction: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const query = new URLSearchParams({ filename: file.name, terms });
    xhr.open("PUT", `/api/videos/upload?${query}`);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    xhr.onload = () =>
      xhr.status === 201 ? resolve() : reject(new Error(`Falha no envio (${xhr.status}).`));
    xhr.onerror = () => reject(new Error("Falha no envio. O ClipMint está aberto?"));
    xhr.send(file);
  });
}

/** The revision in the URL makes the browser load the new file after a change. */
export const clipUrl = (id: string, clip: Clip) =>
  `/api/videos/${id}/clips/${clip.index}/file?revision=${clip.revision}`;
