import { useEffect, useState } from 'react';
import { getHealth, getMode, setMode as apiSetMode, getVersion, getBackupStatus, createBackup } from '../lib/api';
import { Settings2, Download, RefreshCw } from 'lucide-react';

export default function Settings() {
  const [health, setHealth] = useState<any>(null);
  const [mode, setModeState] = useState('');
  const [version, setVersion] = useState<any>(null);
  const [backup, setBackup] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [modeChanging, setModeChanging] = useState(false);
  const [backupCreating, setBackupCreating] = useState(false);
  const [backupResult, setBackupResult] = useState('');

  const load = () => {
    setLoading(true);
    Promise.all([
      getHealth().catch(() => null),
      getMode().catch(() => null),
      getVersion().catch(() => null),
      getBackupStatus().catch(() => null),
    ])
      .then(([h, m, v, b]) => {
        setHealth(h);
        setModeState(m?.mode || h?.mode || 'A');
        setVersion(v);
        setBackup(b);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  const handleModeChange = async (newMode: string) => {
    setModeChanging(true);
    setError('');
    try {
      await apiSetMode(newMode);
      setModeState(newMode);
      load();
    } catch (e: any) {
      setError(e.message || 'Failed to change mode');
    }
    setModeChanging(false);
  };

  const handleBackup = async () => {
    setBackupCreating(true);
    setBackupResult('');
    try {
      const result = await createBackup();
      setBackupResult(result.path || result.message || 'Backup created');
      load();
    } catch (e: any) {
      setError(e.message || 'Backup failed');
    }
    setBackupCreating(false);
  };

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Settings</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  const modes = [
    { id: 'A', name: 'Mode A - Local Guardian', desc: 'Rule-based, local ONNX embeddings, EU AI Act compliant' },
    { id: 'B', name: 'Mode B - Smart Local', desc: 'Ollama LLM, local ONNX embeddings, EU AI Act compliant' },
    { id: 'C', name: 'Mode C - Full Power', desc: 'Cloud LLM and embeddings, not EU AI Act compliant' },
  ];

  return (
    <div>
      <div className="flex items-center gap-2 mb-6">
        <Settings2 size={20} className="text-slate-400" />
        <h2 className="text-xl font-semibold text-white">Settings</h2>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {/* Operating Mode */}
      <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 mb-4">
        <h3 className="text-sm font-medium text-white mb-3">Operating Mode</h3>
        <div className="space-y-2">
          {modes.map((m) => (
            <label
              key={m.id}
              className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                mode === m.id
                  ? 'border-blue-500 bg-blue-500/5'
                  : 'border-slate-700 hover:border-slate-600'
              }`}
            >
              <input
                type="radio"
                name="mode"
                checked={mode === m.id}
                onChange={() => handleModeChange(m.id)}
                disabled={modeChanging}
                className="mt-0.5"
              />
              <div>
                <p className="text-sm text-white">{m.name}</p>
                <p className="text-xs text-slate-400 mt-0.5">{m.desc}</p>
              </div>
            </label>
          ))}
        </div>
      </div>

      {/* System Info */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
        {/* Embedding model */}
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
          <h3 className="text-sm font-medium text-white mb-3">Embedding Model</h3>
          <div className="space-y-2">
            <div className="flex justify-between">
              <span className="text-xs text-slate-500">Status</span>
              <span className={`text-xs ${
                health?.components?.embedder?.status === 'ok' ? 'text-green-400' : 'text-amber-400'
              }`}>
                {health?.components?.embedder?.status || 'unknown'}
              </span>
            </div>
            {health?.components?.embedder?.model && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Model</span>
                <span className="text-xs text-slate-300">{health.components.embedder.model}</span>
              </div>
            )}
            {health?.components?.embedder?.dimensions && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Dimensions</span>
                <span className="text-xs text-slate-300">{health.components.embedder.dimensions}</span>
              </div>
            )}
          </div>
        </div>

        {/* LLM provider */}
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
          <h3 className="text-sm font-medium text-white mb-3">LLM Provider</h3>
          <div className="space-y-2">
            <div className="flex justify-between">
              <span className="text-xs text-slate-500">Status</span>
              <span className={`text-xs ${
                health?.components?.llm?.status === 'ok' ? 'text-green-400' :
                health?.components?.llm?.status === 'disabled' ? 'text-amber-400' : 'text-red-400'
              }`}>
                {health?.components?.llm?.status || 'unknown'}
              </span>
            </div>
            {health?.components?.llm?.provider && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Provider</span>
                <span className="text-xs text-slate-300">{health.components.llm.provider}</span>
              </div>
            )}
            {health?.components?.llm?.model && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Model</span>
                <span className="text-xs text-slate-300">{health.components.llm.model}</span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Backup */}
      <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 mb-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-white">Backup</h3>
          <button
            onClick={handleBackup}
            disabled={backupCreating}
            className="flex items-center gap-1 px-3 py-1.5 bg-blue-600 text-white text-sm rounded hover:bg-blue-700 disabled:opacity-50"
          >
            {backupCreating ? (
              <><RefreshCw size={14} className="animate-spin" /> Creating...</>
            ) : (
              <><Download size={14} /> Create Backup</>
            )}
          </button>
        </div>
        {backup && (
          <div className="space-y-2">
            {backup.last_backup && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Last Backup</span>
                <span className="text-xs text-slate-300">
                  {backup.last_backup.replace('T', ' ').slice(0, 19)}
                </span>
              </div>
            )}
            {backup.backup_count !== undefined && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Total Backups</span>
                <span className="text-xs text-slate-300">{backup.backup_count}</span>
              </div>
            )}
            {backup.total_size_mb !== undefined && (
              <div className="flex justify-between">
                <span className="text-xs text-slate-500">Total Size</span>
                <span className="text-xs text-slate-300">{backup.total_size_mb} MB</span>
              </div>
            )}
          </div>
        )}
        {backupResult && (
          <p className="text-xs text-green-400 mt-2">{backupResult}</p>
        )}
      </div>

      {/* Version */}
      <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
        <h3 className="text-sm font-medium text-white mb-3">Version Info</h3>
        <div className="space-y-2">
          {version?.version && (
            <div className="flex justify-between">
              <span className="text-xs text-slate-500">Version</span>
              <span className="text-xs text-slate-300">{version.version}</span>
            </div>
          )}
          {version?.git_hash && (
            <div className="flex justify-between">
              <span className="text-xs text-slate-500">Git Hash</span>
              <span className="text-xs font-mono text-slate-300">{version.git_hash}</span>
            </div>
          )}
          {version?.build_timestamp && (
            <div className="flex justify-between">
              <span className="text-xs text-slate-500">Build</span>
              <span className="text-xs text-slate-300">{version.build_timestamp}</span>
            </div>
          )}
          {version?.rust_version && (
            <div className="flex justify-between">
              <span className="text-xs text-slate-500">Rust</span>
              <span className="text-xs text-slate-300">{version.rust_version}</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
