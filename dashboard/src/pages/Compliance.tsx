import { useEffect, useState } from 'react';
import { getComplianceStatus, getComplianceAudit, getMode } from '../lib/api';
import { ShieldCheck, AlertTriangle } from 'lucide-react';

export default function Compliance() {
  const [status, setStatus] = useState<any>(null);
  const [mode, setMode] = useState<any>(null);
  const [audit, setAudit] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setLoading(true);
    Promise.all([
      getComplianceStatus().catch(() => null),
      getMode().catch(() => null),
      getComplianceAudit(20).catch(() => ({ entries: [] })),
    ])
      .then(([s, m, a]) => {
        setStatus(s);
        setMode(m);
        setAudit(a?.entries || a?.audit || a || []);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Compliance</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  const currentMode = mode?.mode || status?.mode || 'A';
  const isCompliant = currentMode !== 'C';

  return (
    <div>
      <div className="flex items-center gap-2 mb-4">
        <ShieldCheck size={20} className="text-slate-400" />
        <h2 className="text-xl font-semibold text-white">Compliance</h2>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {/* Compliance status cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-6">
        {/* EU AI Act */}
        <div className={`bg-slate-800 rounded-lg border p-4 ${isCompliant ? 'border-green-500/50' : 'border-red-500/50'}`}>
          <div className="flex items-center gap-2 mb-2">
            {isCompliant ? (
              <ShieldCheck size={16} className="text-green-400" />
            ) : (
              <AlertTriangle size={16} className="text-red-400" />
            )}
            <span className="text-sm font-medium text-white">EU AI Act</span>
          </div>
          <span className={`px-2 py-0.5 rounded text-xs ${
            isCompliant ? 'text-green-400 bg-green-400/10' : 'text-red-400 bg-red-400/10'
          }`}>
            {isCompliant ? 'Compliant' : 'Not Compliant'}
          </span>
          <p className="text-xs text-slate-500 mt-2">
            Mode {currentMode} - {isCompliant ? 'All data stays local' : 'Cloud providers used'}
          </p>
        </div>

        {/* Data Locality */}
        <div className={`bg-slate-800 rounded-lg border p-4 ${isCompliant ? 'border-green-500/50' : 'border-amber-500/50'}`}>
          <div className="flex items-center gap-2 mb-2">
            <span className="text-sm font-medium text-white">Data Locality</span>
          </div>
          <span className={`px-2 py-0.5 rounded text-xs ${
            isCompliant ? 'text-green-400 bg-green-400/10' : 'text-amber-400 bg-amber-400/10'
          }`}>
            {isCompliant ? 'Local Only' : 'Cloud Enabled'}
          </span>
          <p className="text-xs text-slate-500 mt-2">
            {isCompliant
              ? 'No data leaves the device'
              : 'Data may be sent to external LLM/embedding providers'}
          </p>
        </div>

        {/* Current Mode */}
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-sm font-medium text-white">Operating Mode</span>
          </div>
          <span className="px-2 py-0.5 rounded text-xs text-blue-400 bg-blue-400/10">
            Mode {currentMode}
          </span>
          <p className="text-xs text-slate-500 mt-2">
            {currentMode === 'A' && 'Local Guardian - rule-based, local embeddings'}
            {currentMode === 'B' && 'Smart Local - Ollama LLM, local embeddings'}
            {currentMode === 'C' && 'Full Power - cloud LLM and embeddings'}
          </p>
        </div>
      </div>

      {/* Audit trail */}
      <div className="bg-slate-800 rounded-lg border border-slate-700">
        <div className="px-4 py-3 border-b border-slate-700">
          <h3 className="text-sm font-medium text-white">Audit Trail</h3>
        </div>

        <div className="grid grid-cols-[140px_100px_100px_1fr_1fr] px-4 py-2 border-b border-slate-700 text-xs text-slate-500 uppercase tracking-wider">
          <span>Timestamp</span>
          <span>Action</span>
          <span>Target Type</span>
          <span>Target ID</span>
          <span>Details</span>
        </div>

        <div className="divide-y divide-slate-700 max-h-96 overflow-y-auto">
          {audit.length === 0 ? (
            <p className="px-4 py-6 text-sm text-slate-500 text-center">No audit entries</p>
          ) : (
            audit.map((entry: any, i: number) => (
              <div key={i} className="grid grid-cols-[140px_100px_100px_1fr_1fr] px-4 py-2 items-center">
                <span className="text-xs font-mono text-slate-400">
                  {entry.timestamp?.slice(0, 19).replace('T', ' ')}
                </span>
                <span className="px-2 py-0.5 rounded text-xs text-blue-400 bg-blue-400/10 w-fit">
                  {entry.action}
                </span>
                <span className="text-xs text-slate-400">{entry.target_type || '-'}</span>
                <span className="text-xs text-slate-500 truncate">{entry.target_id || '-'}</span>
                <span className="text-xs text-slate-500 truncate">
                  {typeof entry.details === 'string' ? entry.details : JSON.stringify(entry.details || '')}
                </span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
