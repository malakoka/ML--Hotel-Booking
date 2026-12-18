import { useMutation, useQuery } from "@tanstack/react-query";

export class ApiError extends Error {
  constructor(message: string, public status: number, public hint?: string | null) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail ?? `${response.status} ${response.statusText}`, response.status, body?.hint);
  }
  return response.json() as Promise<T>;
}

export const api = <T,>(path: string) => request<T>(path);

export const post = <T,>(path: string, body?: unknown) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined });

export function useApi<T>(path: string, options?: { refetchInterval?: number | false; enabled?: boolean }) {
  return useQuery<T, ApiError>({ queryKey: [path], queryFn: () => api<T>(path), ...options });
}

export function usePost<TResult, TBody = unknown>(path: string) {
  return useMutation<TResult, ApiError, TBody>({ mutationFn: (body) => post<TResult>(path, body) });
}
