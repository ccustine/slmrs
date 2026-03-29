// REST API client for slmrs dashboard backend

const BASE_URL = '';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  });
  if (!res.ok) {
    throw new Error(`API error: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

// System
export const getHealth = () => request<any>('/api/health');
export const getVersion = () => request<any>('/api/version');
export const getMode = () => request<any>('/api/mode');
export const setMode = (mode: string) =>
  request<any>('/api/mode', { method: 'PUT', body: JSON.stringify({ mode }) });
export const getEvents = (limit = 50, type?: string) =>
  request<any>(`/api/events?limit=${limit}${type ? `&type=${type}` : ''}`);

// Memories
export const getMemories = (params?: {
  limit?: number; offset?: number; fact_type?: string; lifecycle?: string;
}) => {
  const qs = new URLSearchParams();
  if (params?.limit) qs.set('limit', String(params.limit));
  if (params?.offset) qs.set('offset', String(params.offset));
  if (params?.fact_type) qs.set('fact_type', params.fact_type);
  if (params?.lifecycle) qs.set('lifecycle', params.lifecycle);
  return request<any>(`/api/memories?${qs}`);
};
export const getMemory = (factId: string) => request<any>(`/api/memories/${factId}`);
export const searchMemories = (query: string, limit = 10) =>
  request<any>('/api/memories/search', {
    method: 'POST', body: JSON.stringify({ query, limit }),
  });
export const updateMemory = (factId: string, content: string) =>
  request<any>(`/api/memories/${factId}`, {
    method: 'PUT', body: JSON.stringify({ content }),
  });
export const deleteMemory = (factId: string) =>
  request<any>(`/api/memories/${factId}`, { method: 'DELETE' });

// Stats
export const getStats = () => request<any>('/api/stats');
export const getTimeline = () => request<any>('/api/stats/timeline');
export const getDistribution = () => request<any>('/api/stats/distribution');

// Graph
export const getGraph = (maxNodes = 200) =>
  request<any>(`/api/graph?max_nodes=${maxNodes}`);
export const getEntities = () => request<any>('/api/graph/entities');
export const getEdges = (edgeType?: string) =>
  request<any>(`/api/graph/edges${edgeType ? `?edge_type=${edgeType}` : ''}`);

// Profiles
export const getProfiles = () => request<any>('/api/profiles');
export const createProfile = (name: string, description = '') =>
  request<any>('/api/profiles', {
    method: 'POST', body: JSON.stringify({ name, description }),
  });
export const switchProfile = (name: string) =>
  request<any>(`/api/profiles/${name}/switch`, { method: 'POST' });
export const deleteProfile = (name: string) =>
  request<any>(`/api/profiles/${name}`, { method: 'DELETE' });

// Backup
export const getBackupStatus = () => request<any>('/api/backup/status');
export const createBackup = () => request<any>('/api/backup/create', { method: 'POST' });
export const listBackups = () => request<any>('/api/backup/list');

// Learning
export const getLearningStatus = () => request<any>('/api/learning/status');
export const getLearningPatterns = () => request<any>('/api/learning/patterns');

// Trust
export const getTrustScores = () => request<any>('/api/trust/scores');

// Compliance
export const getComplianceStatus = () => request<any>('/api/compliance/status');
export const getComplianceAudit = (limit = 50) => request<any>(`/api/compliance/audit?limit=${limit}`);

// Lifecycle
export const getLifecycleStatus = () => request<any>('/api/lifecycle/status');
export const compactLifecycle = (dryRun = true) =>
  request<any>('/api/lifecycle/compact', { method: 'POST', body: JSON.stringify({ dry_run: dryRun }) });
