export const API = import.meta.env.DEV ? '/api' : ''

export class RequestError extends Error {
  constructor(readonly status: number, message: string) { super(message) }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init)
  if (!response.ok) {
    if (response.status === 401 && !path.startsWith('/auth/')) {
      window.dispatchEvent(new Event('pulmoguard:session-expired'))
    }
    const error = await response.json().catch(() => ({}))
    throw new RequestError(response.status, typeof error.detail === 'string' ? error.detail : `Requête impossible (${response.status})`)
  }
  return response.status === 204 ? undefined as T : response.json()
}

export const json = (body: object): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})
