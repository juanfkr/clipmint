import { useCallback, useEffect, useState, type DragEvent, type FormEvent } from "react";
import { importUrl, listVideos, retry, upload, type Stage, type Video } from "./api";
import { ClipCard } from "./ClipCard";

const POLL_MS = 1500;

const STAGES: Record<Stage, string> = {
  import: "Importando",
  audio: "Extraindo áudio",
  transcribe: "Transcrevendo",
  select: "Escolhendo trechos",
  render: "Renderizando clips",
};

function statusText({ state, stage, progress }: Video["status"]): string {
  if (state === "queued") return "Na fila";
  if (state === "failed") return "Falhou";
  if (state === "done") return "Pronto";
  return stage ? `${STAGES[stage]} · ${Math.round(progress * 100)}%` : "Iniciando";
}

export function App() {
  const [videos, setVideos] = useState<Video[] | null>(null);
  const [url, setUrl] = useState("");
  const [terms, setTerms] = useState("");
  const [uploading, setUploading] = useState<number | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setVideos(await listVideos());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    let timer: number;
    let active = true;
    const poll = async () => {
      await refresh();
      if (active) timer = window.setTimeout(poll, POLL_MS);
    };
    void poll();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [refresh]);

  const showError = (error: unknown) =>
    setActionError(error instanceof Error ? error.message : String(error));

  async function run(action: () => Promise<unknown>) {
    setActionError(null);
    try {
      await action();
      await refresh();
    } catch (error) {
      showError(error);
    }
  }

  async function sendFile(file: File | undefined) {
    if (!file || uploading !== null) return;
    setUploading(0);
    await run(async () => {
      await upload(file, terms, setUploading);
      setTerms("");
    });
    setUploading(null);
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void run(async () => {
      await importUrl(url, terms);
      setUrl("");
      setTerms("");
    });
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    void sendFile(event.dataTransfer.files[0]);
  }

  return (
    <main onDragOver={(event) => event.preventDefault()} onDrop={onDrop}>
      <header>
        <h1>ClipMint</h1>
        <p className="muted">Vídeos longos viram clips verticais, direto no seu computador.</p>
      </header>

      <section className="import" aria-label="Adicionar vídeo">
        <form onSubmit={onSubmit}>
          <input
            type="url"
            required
            placeholder="https://…"
            aria-label="Endereço do vídeo"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
          />
          <button type="submit">Importar</button>
        </form>
        <label className="terms">
          Nomes e termos falados no vídeo (opcional, preencha antes de enviar)
          <input
            type="text"
            maxLength={300}
            placeholder="evals, a16z, Volta Redonda"
            value={terms}
            onChange={(event) => setTerms(event.target.value)}
          />
        </label>
        <label className="file">
          {uploading === null
            ? "ou escolha um arquivo (também dá para arrastar até aqui)"
            : `Enviando · ${Math.round(uploading * 100)}%`}
          <input
            type="file"
            accept="video/*,.mkv"
            disabled={uploading !== null}
            onChange={(event) => {
              void sendFile(event.target.files?.[0]);
              event.target.value = "";
            }}
          />
        </label>
      </section>

      {offline && (
        <p className="error" role="alert">
          Sem conexão com o ClipMint. Verifique se ele está aberto.
        </p>
      )}
      {actionError && (
        <p className="error" role="alert">
          {actionError}
        </p>
      )}
      {videos?.length === 0 && <p className="muted">Nenhum vídeo ainda.</p>}

      {videos?.map(({ status, clips, pending_layouts }) => (
        <section key={status.id} className="video">
          <h2>{status.title}</h2>
          <div className="status">
            <span>{statusText(status)}</span>
            {status.state === "running" && (
              <progress value={status.progress} aria-label={statusText(status)} />
            )}
            {status.state === "failed" && (
              <button type="button" onClick={() => void run(() => retry(status.id))}>
                Tentar de novo
              </button>
            )}
          </div>
          {status.error && <p className="error">{status.error}</p>}
          <ul className="clips">
            {clips.map((clip) => (
              <ClipCard
                key={clip.index}
                videoId={status.id}
                clip={clip}
                pendingLayout={pending_layouts[clip.index]}
                onChange={() => void refresh()}
                onError={showError}
              />
            ))}
          </ul>
        </section>
      ))}
    </main>
  );
}
