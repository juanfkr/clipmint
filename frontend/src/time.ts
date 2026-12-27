/** Format seconds as m:ss, or h:mm:ss, with tenths when asked. */
export function formatTime(seconds: number, tenths = false): string {
  const total = tenths ? Math.round(seconds * 10) / 10 : Math.floor(seconds);
  const minutes = Math.floor(total / 60);
  const rest = (total - minutes * 60).toFixed(tenths ? 1 : 0).padStart(tenths ? 4 : 2, "0");
  if (minutes < 60) return `${minutes}:${rest}`;
  return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}:${rest}`;
}

/** Read "75", "1:15" or "1:01:15.5" as seconds; null if it is something else. */
export function parseTime(text: string): number | null {
  const clean = text.trim().replace(",", ".");
  if (!/^(\d+:){0,2}\d+(\.\d+)?$/.test(clean)) return null;
  return clean.split(":").reduce((total, part) => total * 60 + Number(part), 0);
}
