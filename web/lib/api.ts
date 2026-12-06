// A small fetch wrapper for the backend: adds the bearer token, turns errors
// into ApiError, and sends the user to /login when the token is rejected.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// The token lives in sessionStorage: gone when the tab closes. JavaScript can
// read it, so an XSS bug would expose it (see docs/auth.md, "Known limits").
const TOKEN_KEY = "jobmatch_token";

export const getToken = (): string | null =>
  typeof window === "undefined" ? null : window.sessionStorage.getItem(TOKEN_KEY);
export const setToken = (token: string) => window.sessionStorage.setItem(TOKEN_KEY, token);
export const clearToken = () => window.sessionStorage.removeItem(TOKEN_KEY);

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

type Options = { method?: string; json?: unknown; form?: FormData | URLSearchParams };

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/** FastAPI errors are {"detail": "text"} or {"detail": [{"msg": ...}]}. */
async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    // not JSON
  }
  return `Request failed (${response.status})`;
}

function unauthorized(response: Response, path: string) {
  // A 401 on the login form itself just means "wrong password": no redirect.
  if (response.status === 401 && !path.startsWith("/auth/login")) {
    clearToken();
    // A full reload on purpose: it drops every piece of in-memory state of the old session.
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination
    window.location.href = "/login";
  }
}

export async function api<T>(path: string, options: Options = {}): Promise<T> {
  const headers: Record<string, string> = { ...authHeaders() };
  let body: BodyInit | undefined;
  if (options.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.json);
  } else if (options.form) {
    body = options.form; // the browser sets the Content-Type (and multipart boundary)
  }
  const response = await fetch(`${API_URL}${path}`, { method: options.method ?? "GET", headers, body });
  if (!response.ok) {
    unauthorized(response, path);
    throw new ApiError(response.status, await errorMessage(response));
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

/**
 * POST and read the reply as Server-Sent Events. (The browser's EventSource
 * can only GET and can't send an Authorization header, so we read the stream
 * ourselves.) Calls onEvent(name, data) for each event.
 */
export async function streamPost(
  path: string,
  json: unknown,
  onEvent: (event: string, data: unknown) => void,
): Promise<void> {
  const response = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(json),
  });
  if (!response.ok || !response.body) {
    unauthorized(response, path);
    throw new ApiError(response.status, await errorMessage(response));
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value.replace(/\r\n/g, "\n");
    let end: number;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) onEvent(event, JSON.parse(data.join("\n")));
    }
  }
}
