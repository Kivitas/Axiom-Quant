export class ApiError extends Error {
  constructor(status, type, message) {
    super(message);
    this.status = status;
    this.type = type;
  }
}

export async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    if (e && e.name === "AbortError") throw new ApiError(0, "StoppedWaiting", "this page stopped waiting for the answer (the server may still finish computing it)");
    throw new ApiError(0, "NetworkError", String(e && e.message ? e.message : e));
  }
  let body = null;
  const text = await res.text();
  if (text) {
    try {
      body = JSON.parse(text);
    } catch (_) {
      body = null;
    }
  }
  if (!res.ok) {
    const e = body && body.error;
    if (e && (e.type || e.message)) throw new ApiError(res.status, e.type || "HTTP " + res.status, e.message || "");
    throw new ApiError(res.status, "HTTP " + res.status, text || res.statusText);
  }
  return body;
}

export const getJSON = (p) => api(p);
// job: id under which the server can cancel this computation (DELETE /api/jobs/{id})
export const sendJSON = (p, method, body, signal, job) =>
  api(p, { method, headers: { "Content-Type": "application/json", ...(job ? { "X-Axiom-Job": job } : {}) }, body: JSON.stringify(body), signal });
