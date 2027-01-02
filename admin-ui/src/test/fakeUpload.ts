/**
 * 055: a stand-in for the weights upload that records every request (method, url, headers, body) and answers
 * with a canned envelope. Install with `installFakeUpload()`; read `FakeUpload.requests`.
 *
 * Since 2026-12-28 (055 debt: upload progress) the upload goes through `XMLHttpRequest`, whose
 * `upload.onprogress` reports the bytes sent; `fetch` is still stubbed for whatever else the page fetches. By
 * default an upload reports its whole body once, then answers. With `FakeUpload.hold = true` it waits: the test
 * calls `FakeUpload.progress(sent)` and then `FakeUpload.finish()` (or `FakeUpload.fail()` for a lost connection).
 */
import { vi } from 'vitest';

export interface RecordedRequest {
  method: string;
  url: string;
  headers: Record<string, string>;
  body: unknown;
}

type Listener = ((event: { loaded: number; total: number; lengthComputable: boolean }) => void) | null;

class FakeXhr {
  upload: { onprogress: Listener } = { onprogress: null };
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onabort: (() => void) | null = null;
  status = 0;
  statusText = '';
  responseText = '';
  private method = 'GET';
  private url = '';
  private headers: Record<string, string> = {};
  private size = 0;

  open(method: string, url: string) {
    this.method = method;
    this.url = url;
  }

  setRequestHeader(name: string, value: string) {
    this.headers[name] = value;
  }

  getResponseHeader(name: string): string | null {
    return name.toLowerCase() === 'content-type' ? 'application/json' : null;
  }

  send(body: unknown) {
    this.size = body instanceof Blob ? body.size : 0;
    FakeUpload.requests.push({ method: this.method, url: this.url, headers: { ...this.headers }, body });
    FakeUpload.current = this;
    if (!FakeUpload.hold) {
      setTimeout(() => {
        this.report(this.size);
        this.answer();
      }, 0);
    }
  }

  report(sent: number) {
    this.upload.onprogress?.({ loaded: sent, total: this.size, lengthComputable: true });
  }

  answer() {
    this.status = FakeUpload.answer.status;
    this.responseText = JSON.stringify(FakeUpload.answer.body);
    this.onload?.();
  }
}

export const FakeUpload = {
  requests: [] as RecordedRequest[],
  answer: { status: 200, body: { success: true, data: {} } as unknown },
  /** When true, an upload waits for `progress()` and `finish()` / `fail()`. */
  hold: false,
  current: null as FakeXhr | null,
  progress(sent: number) {
    FakeUpload.current?.report(sent);
  },
  finish() {
    FakeUpload.current?.answer();
  },
  fail() {
    FakeUpload.current?.onerror?.();
  },
};

export function installFakeUpload(answer?: { status: number; body: unknown }) {
  FakeUpload.requests = [];
  FakeUpload.answer = answer ?? { status: 200, body: { success: true, data: {} } };
  FakeUpload.hold = false;
  FakeUpload.current = null;
  vi.stubGlobal('XMLHttpRequest', FakeXhr);
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init: RequestInit = {}) => {
      // The weights route must not be fetched any more (it would report no progress): record it so a test sees it.
      if (/\/weights$/.test(url)) {
        FakeUpload.requests.push({
          method: `fetch:${init.method ?? 'GET'}`,
          url,
          headers: { ...(init.headers as Record<string, string>) },
          body: init.body,
        });
      }
      // Anything else the page fetches (its other panels) gets an empty list.
      return new Response(JSON.stringify({ success: true, data: [] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    }),
  );
}

export function refusal(code: string, message = `refused: ${code}`, status = 409) {
  return { status, body: { success: false, data: null, error: { code, message } } };
}

/** A File of exactly `bytes` bytes. */
export function fileOfSize(bytes: number, name = 'head.safetensors'): File {
  return new File([new Uint8Array(bytes)], name, { type: 'application/octet-stream' });
}
