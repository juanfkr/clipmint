import { useEffect, useState, type FormEvent } from "react";
import { editClip, listSentences, type Clip, type Layout, type Sentence } from "./api";
import { formatTime, parseTime } from "./time";

const LAYOUTS: Record<Layout | "auto", string> = {
  auto: "Automático, por cena",
  face: "Recorte no rosto",
  fit: "Quadro inteiro",
  split: "Webcam + conteúdo",
};
const MIN_SECONDS = 3;
const MAX_SECONDS = 180;
/** How far from the clip the listed sentences go. */
const CONTEXT_SECONDS = 90;
/** Silence kept after the last word. */
const END_PADDING = 0.3;

interface Props {
  videoId: string;
  clip: Clip;
  onSaved: () => void;
  onError: (error: unknown) => void;
}

function label({ start, text }: Sentence): string {
  return `${formatTime(start)} ${text.length > 70 ? `${text.slice(0, 70)}…` : text}`;
}

export function ClipEditor({ videoId, clip, onSaved, onError }: Props) {
  const [sentences, setSentences] = useState<Sentence[]>([]);
  const [start, setStart] = useState(formatTime(clip.start, true));
  const [end, setEnd] = useState(formatTime(clip.end, true));
  const [layout, setLayout] = useState<Layout | "auto">(clip.chosen_layout ?? "auto");
  const [cutPauses, setCutPauses] = useState(clip.cut_pauses);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let active = true;
    listSentences(videoId).then(
      (all) => active && setSentences(all),
      (error) => active && onError(error),
    );
    return () => {
      active = false;
    };
    // Only when the editor opens: onError changes on every render of the page.
  }, [videoId]);

  const from = parseTime(start);
  const to = parseTime(end);
  const length = from !== null && to !== null ? to - from : null;
  const valid = length !== null && length >= MIN_SECONDS && length <= MAX_SECONDS;

  const nearby = sentences
    .map((sentence, index) => ({ ...sentence, index }))
    .filter((s) => s.end > clip.start - CONTEXT_SECONDS && s.start < clip.end + CONTEXT_SECONDS);
  // The sentence that contains each time, so that the lists follow what is typed.
  const first = nearby.find((s) => from !== null && s.end > from + 0.05)?.index;
  const last = nearby.findLast((s) => to !== null && s.start < to - 0.05)?.index;

  function endAt(index: number) {
    const next = sentences[index + 1]?.start ?? Infinity;
    const { end: finish } = sentences[index];
    setEnd(formatTime(Math.max(finish, Math.min(finish + END_PADDING, next)), true));
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (from === null || to === null || !valid) return;
    setSaving(true);
    try {
      await editClip(videoId, clip.index, {
        start: from,
        end: to,
        layout: layout === "auto" ? null : layout,
        cut_pauses: cutPauses,
      });
      onSaved();
    } catch (error) {
      onError(error);
      setSaving(false);
    }
  }

  return (
    <form className="editor" onSubmit={onSubmit}>
      <label>
        Primeira frase
        <select
          value={first ?? ""}
          onChange={(event) =>
            setStart(formatTime(sentences[Number(event.target.value)].start, true))
          }
        >
          {nearby.map((sentence) => (
            <option key={sentence.index} value={sentence.index}>
              {label(sentence)}
            </option>
          ))}
        </select>
      </label>
      <label>
        Última frase
        <select value={last ?? ""} onChange={(event) => endAt(Number(event.target.value))}>
          {nearby.map((sentence) => (
            <option key={sentence.index} value={sentence.index}>
              {label(sentence)}
            </option>
          ))}
        </select>
      </label>
      <div className="times">
        <label>
          Início
          <input value={start} onChange={(event) => setStart(event.target.value)} />
        </label>
        <label>
          Fim
          <input value={end} onChange={(event) => setEnd(event.target.value)} />
        </label>
      </div>
      <p className={valid ? "muted" : "error"} role="status">
        {length === null
          ? "Use tempos como 1:15 ou 1:15.5."
          : valid
            ? `Trecho de ${Math.round(length)}s`
            : `O trecho precisa ter de ${MIN_SECONDS} a ${MAX_SECONDS} segundos.`}
      </p>
      <label>
        Layout
        <select value={layout} onChange={(event) => setLayout(event.target.value as Layout)}>
          {Object.entries(LAYOUTS).map(([value, text]) => (
            <option key={value} value={value}>
              {text}
            </option>
          ))}
        </select>
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={cutPauses}
          onChange={(event) => setCutPauses(event.target.checked)}
        />
        Cortar pausas longas
      </label>
      <button type="submit" disabled={!valid || saving}>
        Gerar de novo
      </button>
    </form>
  );
}
