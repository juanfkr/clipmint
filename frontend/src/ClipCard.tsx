import { useState } from "react";
import { clipUrl, type Clip, type ClipEdit } from "./api";
import { ClipEditor } from "./ClipEditor";
import { formatTime } from "./time";

interface Props {
  videoId: string;
  clip: Clip;
  pendingEdit: ClipEdit | undefined;
  onChange: () => void;
  onError: (error: unknown) => void;
}

export function ClipCard({ videoId, clip, pendingEdit, onChange, onError }: Props) {
  const [editing, setEditing] = useState(false);
  const url = clipUrl(videoId, clip);
  return (
    <li className="clip">
      {clip.layout ? (
        <video src={url} controls preload="metadata" playsInline aria-label={clip.title} />
      ) : (
        <div className="placeholder">Aguardando renderização</div>
      )}
      <h3>{clip.title}</h3>
      <p className="muted">
        {formatTime(clip.start)} a {formatTime(clip.end)} ·{" "}
        {Math.round(clip.length ?? clip.end - clip.start)}s · nota {clip.score}
      </p>
      {clip.reason && <p>{clip.reason}</p>}
      {clip.layout && (
        <div className="actions">
          <button
            type="button"
            aria-expanded={editing}
            disabled={pendingEdit !== undefined}
            onClick={() => setEditing(!editing)}
          >
            {editing ? "Fechar" : "Ajustar"}
          </button>
          <a className="button" href={`${url}&download=true`}>
            Baixar
          </a>
        </div>
      )}
      {editing && !pendingEdit && (
        <ClipEditor
          videoId={videoId}
          clip={clip}
          onSaved={() => {
            setEditing(false);
            onChange();
          }}
          onError={onError}
        />
      )}
      {pendingEdit && (
        <p className="muted" role="status">
          Nova versão na fila…
        </p>
      )}
    </li>
  );
}
