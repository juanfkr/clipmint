import { changeLayout, clipUrl, type Clip, type Layout } from "./api";

const LAYOUTS: Record<Layout, string> = {
  face: "Recorte no rosto",
  fit: "Quadro inteiro",
};

function formatTime(seconds: number): string {
  const total = Math.floor(seconds);
  const parts = [Math.floor(total / 60) % 60, total % 60];
  if (total >= 3600) parts.unshift(Math.floor(total / 3600));
  return parts.map((part) => String(part).padStart(2, "0")).join(":");
}

interface Props {
  videoId: string;
  clip: Clip;
  pendingLayout: Layout | undefined;
  onChange: () => void;
  onError: (error: unknown) => void;
}

export function ClipCard({ videoId, clip, pendingLayout, onChange, onError }: Props) {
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
        {formatTime(clip.start)} a {formatTime(clip.end)} · {Math.round(clip.end - clip.start)}s ·
        nota {clip.score}
      </p>
      {clip.reason && <p>{clip.reason}</p>}
      {clip.layout && (
        <div className="actions">
          <label>
            Layout
            <select
              value={pendingLayout ?? clip.layout}
              disabled={pendingLayout !== undefined}
              onChange={(event) =>
                changeLayout(videoId, clip.index, event.target.value as Layout).then(
                  onChange,
                  onError,
                )
              }
            >
              {Object.entries(LAYOUTS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <a className="button" href={`${url}&download=true`}>
            Baixar
          </a>
        </div>
      )}
      {pendingLayout && <p className="muted">Novo layout na fila…</p>}
    </li>
  );
}
