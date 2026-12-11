declare const where: string;

export function send(): Promise<Response> {
  return fetch(where, { method: 'POST' });
}

send();
